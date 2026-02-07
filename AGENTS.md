# Repository Guidelines

## Project Structure & Module Organization
- `app/main.py`: FastAPI service entrypoint (`/v1/audio/transcriptions`, health, readiness, models).
- `app/test_load_slam.py`: lightweight model-load validation script for SALM.
- `requirements.txt`: Python dependencies (FastAPI, Uvicorn, NeMo, Torch ecosystem).
- `docker-compose.yml` and `Dockerfile`: containerized runtime with GPU support.
- `.env.example` -> `.env`: local configuration template; keep secrets out of Git.
- `models/` and `hf/`: local model/cache data mounted into containers.

## Build, Test, and Development Commands
- `cp .env.example .env`: create local configuration.
- `docker compose up -d --build`: build and start the ASR API on port `8000`.
- `docker compose logs -f canary-asr`: stream startup/inference logs.
- `curl http://localhost:8000/readyz`: verify model readiness.
- `python -m uvicorn app.main:app --host 0.0.0.0 --port 8000`: run locally (outside Docker) when GPU/runtime deps are installed.
- `python app/test_load_slam.py --model-id nvidia/canary-qwen-2.5b`: validate model loading and memory behavior.

## Coding Style & Naming Conventions
- Follow PEP 8 with 4-space indentation and clear type hints where used.
- Use `snake_case` for functions/variables, `UPPER_SNAKE_CASE` for module constants (for example `MODEL_ID`).
- Keep API behavior explicit: validate request parameters and return structured HTTP errors.
- Prefer small helper functions for subprocess/model logic (pattern used by `_convert_audio_to_wav16k_mono` and `_transcribe`).

## Testing Guidelines
- Treat `app/test_load_slam.py` as a smoke test for model initialization and GPU placement.
- Add focused API tests for request validation and response formats when modifying endpoints.
- Name new tests `test_<behavior>.py` and keep them close to the code under test (for example under `app/`).

## Commit & Pull Request Guidelines
- Git metadata is not available in this workspace snapshot, so follow a consistent convention: imperative, scoped commit subjects (example: `api: enforce english-only transcription`).
- Keep commits atomic and include config/docs updates when behavior changes.
- PRs should include: purpose, key changes, validation steps (commands run), and sample request/response payloads for API-impacting changes.

## Security & Configuration Tips
- Do not commit real API keys in `.env`.
- Verify NVIDIA runtime access (`nvidia-smi`) before debugging app startup failures.
- Use mounted `./models` cache to avoid repeated large model downloads.
