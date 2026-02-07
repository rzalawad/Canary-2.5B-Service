# Canary OpenAI-Compatible Transcription Server

OpenAI-compatible speech-to-text server for NVIDIA Canary (`nvidia/canary-qwen-2.5b`) via NeMo SALM.

This service is designed to be a drop-in backend for clients that already speak the OpenAI Audio Transcriptions API format.

## Features

- OpenAI-compatible endpoint: `POST /v1/audio/transcriptions`
- Model listing endpoint: `GET /v1/models`
- Health and readiness probes: `GET /healthz`, `GET /readyz`
- Bearer token auth via `OPENAI_API_KEY`
- Docker Compose deployment with persistent model cache
- Input audio normalization to 16 kHz mono using `ffmpeg`

## API Compatibility

Implemented endpoints:

- `POST /v1/audio/transcriptions`
- `GET /v1/models`
- `GET /healthz`
- `GET /readyz`

Supported `response_format` values:

- `json`
- `text`
- `verbose_json`
- `srt`
- `vtt`

Notes:

- Server is configured for English transcription (`language=en`) only.
- `model` accepts the configured Canary model and common OpenAI alias values exposed by the server.

## Prerequisites

- Linux host with NVIDIA GPU
- NVIDIA drivers installed and working (`nvidia-smi`)
- NVIDIA Container Toolkit configured for Docker
- Docker Engine + Docker Compose v2

## Quick Start (Docker Compose)

1. Create local environment file:

```bash
cp .env.example .env
```

2. Start the server:

```bash
docker compose up -d --build
```

3. Follow startup logs (first boot may take time while model artifacts download):

```bash
docker compose logs -f canary-asr
```

4. Verify readiness:

```bash
curl http://localhost:8000/readyz
```

## Configuration

Set values in `.env`:

- `OPENAI_API_KEY`: required bearer token for API access
- `ASR_MODEL_ID`: model id (default: `nvidia/canary-qwen-2.5b`)
- `ASR_PROMPT`: default prompt prepended to transcription request
- `ASR_MAX_NEW_TOKENS`: generation limit (default: `256`)
- `HF_TOKEN`: optional Hugging Face token for authenticated pulls

Docker Compose mounts:

- `./models` on host -> `/models` in container

This keeps model/cache data across container restarts. The `models/` directory is ignored by git.

## Usage Example

```bash
curl -sS -X POST "http://localhost:8000/v1/audio/transcriptions" \
  -H "Authorization: Bearer local-dev-key" \
  -F "model=nvidia/canary-qwen-2.5b" \
  -F "language=en" \
  -F "response_format=json" \
  -F "file=@/absolute/path/to/audio.wav"
```

Example response:

```json
{"text":"...transcribed text..."}
```

## OpenAI Client Integration

Use this server as your OpenAI-compatible base:

- Base URL: `http://localhost:8000/v1`
- API Key: value of `OPENAI_API_KEY`
- Model: `nvidia/canary-qwen-2.5b`

Transcription route:

- `POST /audio/transcriptions` (under the `/v1` base URL)

## Local Run (Without Docker)

If your host already has compatible CUDA/PyTorch/NeMo dependencies:

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
