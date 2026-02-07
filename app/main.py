import gc
import logging
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

import torch
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from nemo.collections.speechlm2.models import SALM

logger = logging.getLogger("canary_server")

MODEL_ID = os.getenv("ASR_MODEL_ID", "nvidia/canary-qwen-2.5b")
API_KEY = os.getenv("OPENAI_API_KEY", "")
USER_PROMPT = os.getenv("ASR_PROMPT", "Transcribe the following:")
MAX_NEW_TOKENS = int(os.getenv("ASR_MAX_NEW_TOKENS", "256"))
OPENAI_MODEL_ALIASES = {
    "whisper-1",
    "gpt-4o-transcribe",
    "gpt-4o-mini-transcribe",
    "gpt-4o-mini-transcribe-2025-12-15",
    "gpt-4o-transcribe-diarize",
}
_extra_aliases = {
    alias.strip() for alias in os.getenv("ASR_MODEL_ALIASES", "").split(",") if alias.strip()
}
SUPPORTED_MODEL_IDS = {MODEL_ID, *OPENAI_MODEL_ALIASES, *_extra_aliases}

MODEL_LOCK = threading.Lock()
MODEL = None

app = FastAPI(title="Canary-Qwen OpenAI Transcription API", version="0.1.0")


def check_auth(authorization: Optional[str] = Header(default=None)) -> None:
    if not API_KEY:
        return

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")

    provided = authorization.split(" ", 1)[1].strip()
    if provided != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


def _convert_audio_to_wav16k_mono(input_path: Path, output_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed: {result.stderr.strip()}")


def _transcribe(wav_path: Path, prompt_override: Optional[str], max_new_tokens: int) -> str:
    assert MODEL is not None

    prompt_text = prompt_override.strip() if prompt_override else USER_PROMPT
    prompts = [
        [
            {
                "role": "user",
                "content": f"{prompt_text} {MODEL.audio_locator_tag}",
                "audio": [str(wav_path)],
            }
        ]
    ]

    answer_ids = MODEL.generate(prompts=prompts, max_new_tokens=max_new_tokens)
    text = MODEL.tokenizer.ids_to_text(answer_ids[0].cpu()).strip()
    return text


def _is_supported_model_id(model_id: str) -> bool:
    return model_id in SUPPORTED_MODEL_IDS


def _is_supported_language(language: str) -> bool:
    normalized = language.strip().lower()
    if normalized in {"", "auto", "english"}:
        return True
    primary = normalized.replace("_", "-").split("-", 1)[0]
    return primary == "en"


@app.on_event("startup")
def startup_event() -> None:
    global MODEL
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in container. Check NVIDIA runtime/GPU config.")

    gpu_name = torch.cuda.get_device_name(0)
    logger.info("CUDA available. Using GPU: %s", gpu_name)

    start = time.time()
    logger.info("Loading model: %s", MODEL_ID)
    MODEL = SALM.from_pretrained(MODEL_ID)
    MODEL = MODEL.eval().cuda()
    gc.collect()
    torch.cuda.synchronize()
    logger.info("Model loaded in %.2fs", time.time() - start)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> dict:
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    return {"status": "ready", "model": MODEL_ID}


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model: str = Form(default=MODEL_ID),
    language: str = Form(default="en"),
    prompt: Optional[str] = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: Optional[float] = Form(default=None),
    stream: Optional[bool] = Form(default=False),
    timestamp_granularities: Optional[str] = Form(default=None),
    include: Optional[str] = Form(default=None),
    max_new_tokens: int = Form(default=MAX_NEW_TOKENS),
    _: None = Depends(check_auth),
):
    del temperature, stream, timestamp_granularities, include

    if not _is_supported_model_id(model):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model '{model}'. Supported values include {sorted(SUPPORTED_MODEL_IDS)}",
        )

    if not _is_supported_language(language):
        raise HTTPException(status_code=400, detail="This server is configured for English transcription only")

    if max_new_tokens <= 0:
        raise HTTPException(status_code=400, detail="max_new_tokens must be > 0")

    suffix = Path(file.filename or "audio").suffix or ".wav"
    with tempfile.TemporaryDirectory(prefix="asr_") as td:
        td_path = Path(td)
        input_path = td_path / f"input{suffix}"
        wav_path = td_path / "normalized.wav"

        payload = await file.read()
        input_path.write_bytes(payload)

        try:
            _convert_audio_to_wav16k_mono(input_path, wav_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid audio input: {exc}") from exc

        with MODEL_LOCK:
            try:
                text = _transcribe(wav_path, prompt, max_new_tokens)
            except Exception as exc:
                logger.exception("Transcription failed")
                raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}") from exc

    if response_format == "text":
        return PlainTextResponse(content=text)

    if response_format == "verbose_json":
        return JSONResponse(
            {
                "task": "transcribe",
                "language": "en",
                "duration": None,
                "text": text,
                "segments": [],
                "words": [],
            }
        )

    if response_format == "json":
        return JSONResponse({"text": text})

    if response_format in {"srt", "vtt"}:
        # Minimal compatibility for clients requesting subtitle formats.
        if response_format == "srt":
            body = "1\n00:00:00,000 --> 00:00:10,000\n" + text + "\n"
        else:
            body = "WEBVTT\n\n00:00:00.000 --> 00:00:10.000\n" + text + "\n"
        return PlainTextResponse(content=body)

    raise HTTPException(status_code=400, detail=f"Unsupported response_format '{response_format}'")


@app.get("/v1/models")
def list_models(_: None = Depends(check_auth)) -> dict:
    now = int(time.time())
    models = [
        {
            "id": model_id,
            "object": "model",
            "created": now,
            "owned_by": "nvidia" if model_id == MODEL_ID else "openai-compatible",
        }
        for model_id in sorted(SUPPORTED_MODEL_IDS)
    ]
    return {
        "object": "list",
        "data": models,
    }
