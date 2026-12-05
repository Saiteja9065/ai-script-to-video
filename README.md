# AI Script-to-Video Generator — Starter MVP

This is a starter application for turning a text script into separate English and Telugu vertical MP4 videos.

## What this MVP does

1. Accepts a script through Streamlit or the FastAPI endpoint.
2. Uses Ollama to produce a scene plan and Telugu translation. If Ollama is unavailable, it uses a deterministic fallback (the fallback does **not** translate English into Telugu).
3. Generates English and Telugu narration using Edge TTS.
4. Creates simple local abstract artwork with Pillow. This is a placeholder visual provider, not AI image generation.
5. Uses FFmpeg to create 9:16 videos with a slow zoom effect.
6. Generates visual assets once per job and reuses them for both language versions.

## Limitations — read before treating this as production software

- This is an MVP, not a production-ready application.
- `target_duration_seconds` is accepted by the API/UI but is not yet used to retime or truncate narration. Actual duration follows the generated speech.
- No timed subtitles, word alignment, AI video clips, character bible, persistent job database, cancellation, or resume support.
- If Ollama is unavailable or omits any Telugu translation, a Telugu-requested job fails with a clear warning instead of synthesizing English as Telugu. English-only generation can still use the deterministic scene fallback.
- Edge TTS requires network access and its availability/terms may change.
- The Pillow artwork is abstract placeholder artwork. No external image API is configured.
- Jobs are stored in memory; restarting FastAPI loses job status, though rendered files remain on disk.
- Test Telugu font rendering and audio output on the target Windows machine.
- The project does not include API keys.
- Completed output metadata includes the measured MP4 duration. `/jobs/{job_id}` retains the legacy string paths in `outputs` and adds `output_details` with duration and job-scoped download URL. The target duration is informational; narration is never truncated to force the requested length.
- Job-scoped downloads use `/jobs/{job_id}/download/{filename}`. The legacy `/download/{filename}` remains available; if multiple jobs have that filename, it returns HTTP 409 and directs clients to the job-scoped path.

## Prerequisites

- Python 3.10 or newer
- FFmpeg and FFprobe installed and available on `PATH`
- Ollama installed and running, with a model pulled (default: `llama3.2`)
- Internet access for Edge TTS

Check:
```powershell
python --version
ffmpeg -version
ffprobe -version
ollama list
```

If Ollama is installed but the model is missing:
```powershell
ollama pull llama3.2
```
If Ollama is already running in the background, do not start a second `ollama serve` process.

## Windows setup

Open PowerShell in the project root:
```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Start the backend in terminal 1:
```powershell
uvicorn backend.main:app --reload --port 8000
```
API docs: http://localhost:8000/docs

Start the frontend in terminal 2:
```powershell
streamlit run frontend/app.py
```
Frontend: http://localhost:8501

## Direct API test

```powershell
$body = @{
  script = "A small idea can change a community. One person starts helping a neighbour, and soon the entire street joins."
  title = "Small Actions"
  generate_english = $true
  generate_telugu = $true
  max_scenes = 4
  target_duration_seconds = 60
  aspect_ratio = "9:16"
} | ConvertTo-Json

Invoke-RestMethod -Uri http://localhost:8000/generate -Method Post -ContentType "application/json" -Body $body
```

Use the returned `job_id` with `GET /jobs/{job_id}`. New clients should use the `download_url` in each output (for example, `/jobs/{job_id}/download/english.mp4`). The legacy `/download/english.mp4` path continues to work when its filename is unambiguous.

## Tests

Install dependencies, then run from the project root:
```powershell
python -m pytest -q
```

The automated suite covers legacy request defaults, API validation and job responses, scene planning and explicit translation failure, collision-safe downloads, and FFmpeg renderer workflow/duration reporting. The renderer workflow test mocks subprocess calls; to verify a real MP4 manually, install FFmpeg/FFprobe, Ollama, and Edge TTS dependencies and complete a generation through the UI/API.

## API endpoints

- `GET /` — health/info
- `POST /generate` — queue a generation job
- `GET /jobs/{job_id}` — poll job status
- `GET /download/{filename}` — download generated MP4

## Next development step

Use the accompanying `ai-script-to-video-architecture.md` as the target design reference. Ask your coding agent to inspect this source tree first and report findings. Do not ask it to implement all roadmap phases at once. Stabilize this MVP and add tests before introducing provider abstractions.
