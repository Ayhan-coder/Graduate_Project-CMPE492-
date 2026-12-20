# Mobile Evaluation App

`mobile_eval_app/` contains two independent Android Gradle applications plus the collection infrastructure used for the blinded human study (49 participants).

## Android Apps

| App | Package | Purpose |
|---|---|---|
| `android/app` | `edu.boun.cmpe492.edutermeval` | **Evaluation survey shell** — `MainActivity.kt` hosts a WebView (`assets/index.html`) with an `AndroidBridge` JS interface (draft save/load, share report, POST `/submit`) |
| `android/studio` | `edu.boun.cmpe492.edutermstudio` | **Full EduTerm AI studio shell** — `StudioActivity.kt` hosts `mobile_studio.html`; `EvrenJsBridge` exposes YouTube metadata, term extraction, Socratic chat, Manimator scripts, native TTS, clipboard, EVREN ping |

- `EvrenApiClient.kt` implements the EVREN `/chat/completions` protocol (Bearer auth, reasoning-effort fallback, think-tag stripping, JSON slicing). It reads `EVREN_API_KEY` / `EVREN_BASE_URL` from `experiments/.env` or `.env` **at build time** — never hardcode keys.
- `StudioDownload.kt` handles MediaStore downloads on Android Q+.

## Collection Infrastructure

- **`collector_server.py`** — zero-dependency stdlib HTTP server (`/health`, `/stats`, `/submit`); persists per-submission JSON into `experiments/outputs/human_eval_submissions/` and aggregates `submissions_summary.csv`.
- **`phone_gateway.py`** — Starlette/Uvicorn HTTPS proxy with a self-signed CA + pairing code; forwards authenticated phone requests to the desktop studio at `http://127.0.0.1:7860` (Wi-Fi pairing).
- **`google_forms/`, `google_forms_v2/`** — Google Apps Script templates for the survey; `sync_v2_from_hpc_stimuli.py` regenerates the v2 stimuli manifest from HPC job outputs.

## Run on an Emulator

```bat
cd mobile_eval_app
start_emulator_and_app.bat
```

Boots the `knb_phone` AVD, waits for boot, installs the debug APK, and launches `MainActivity` via ADB.

See also: [[Experiments and Benchmarks]] · [[Architecture]]