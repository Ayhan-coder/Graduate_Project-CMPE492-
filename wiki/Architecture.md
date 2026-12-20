# Architecture

The pipeline consists of three tightly coupled, hardware-aware layers. The repository is a flat collection of sibling modules (not a Python package); coupling is via documented CLI contracts, fixed port conventions, and JSON artifacts.

## Three-Layer Pipeline

```
Raw Lecture Audio (TR / EN)
        │  VAD chunking (30 s windows, 16 kHz mono)
        ▼
Layer 1 — Speech-to-Text / ASR
        │  Whisper Large-v3 / Turbo / Medium, Qwen3-ASR, Nemotron
        ▼
Layer 2 — Semantic Analysis & Ontology Grounding
        │  Term extraction (EduTerm 14B DPO, Qwen 3.5, Bilge, Kumru)
        │  CEFR-B1 simplification (Ateşman & Flesch readability)
        │  Hybrid retrieval (BM25 + TF-IDF RRF) over subject glossaries
        │  Prerequisite DAG (NetworkX topological verifier)
        ▼
Layer 3 — Generative Explainer Studio & Multimodal UX
           Scenario planner → Manimator (Manim) video engine
           Edge-TTS neural voice sync → FFmpeg 1080p MP4
           Interactive EduTerm AI Studio (FastAPI + responsive web GUI)
```

## Module Map

| Directory | Responsibility |
|---|---|
| `experiments/` | Canonical benchmark, fine-tuning, RAG grounding, and FastAPI GUI code — everything else drives this |
| Root `run_*.bat` / `step*.py` | Windows launchers + Whisper → dataset → QLoRA banking-domain adaptation pipeline |
| `run_hpc_*.py` + `submit_*.sbatch` | HPC training/benchmark entry points paired with SLURM job scripts (Boğaziçi cluster) |
| `mobile_eval_app/` | Android WebView shells consuming the FastAPI endpoints; submission collector; phone gateway |
| `presentation/` | Marp slides, interactive HTML deck, demo video assembly |
| `notes/`, `paper/`, `Boğaziçi_report_template/` | LaTeX/Markdown thesis, posters, IEEE paper sources and figure generation |
| `FINAL_TESLIM_22ARALIK/` | Official final submission (report, A0 poster, demo video) |
| `GUNCEL_TESLIM_PDFLERI/` | Earlier compiled deliverable PDFs (archive) |

## Coupling Conventions

- **No shared Python package** across modules; scripts communicate through JSON/JSONL artifacts in `experiments/outputs/` and fixed CLI contracts.
- **Fixed ports:** FastAPI studio on `:7860`, presentation server on `:8000`.
- **Configuration:** environment-based via `.env` files (e.g. `EVREN_API_KEY`, `EVREN_BASE_URL`) and `os.environ`.
- **Dependency direction:** training → evaluation → reporting; GUI/mobile shells consume the experiment layer, never the reverse.

See also: [[Getting Started]] · [[Experiments and Benchmarks]] · [[HPC and SLURM]]