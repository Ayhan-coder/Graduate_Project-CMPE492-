# Getting Started

## Prerequisites

- **Python 3.10+**, PyTorch 2.6 (CUDA build for GPU experiments)
- **FFmpeg / ffprobe** on PATH (video assembly, audio processing)
- Windows launchers assume PowerShell / cmd; all core scripts are cross-platform Python
- Optional: Android SDK + ADB (mobile evaluation app), LaTeX (`latexmk`) for report compilation

## Setup

```bash
git clone git@github.com:Ayhan-coder/Graduate_Project-CMPE492-.git
cd Graduate_Project-CMPE492-

pip install -r experiments/requirements.txt
python experiments/check_env.py
```

Configuration is environment-based: copy/create `.env` (root or `experiments/.env`) for cloud endpoints, e.g. `EVREN_API_KEY`, `EVREN_BASE_URL`. Never commit credentials.

## 1-Click Launchers (Windows)

| Launcher | What it starts | URL |
|---|---|---|
| `run_gui.bat` | EduTerm AI Studio (FastAPI + GUI, crash-restart loop) | http://localhost:7860 |
| `run_presentation.bat` | Interactive defense deck server | http://localhost:8000 |
| `run_annotation_tool.bat` / `.ps1` | Lecture annotation tool | — |
| `run_asr_gold_tool.bat` | ASR gold-reference tooling | — |

## Core Commands

```bash
# ASR / SLM local GPU benchmark
python experiments/benchmark_srm_slm.py

# Long-form chunked transcription of the corpus
python experiments/data/download_and_transcribe_corpus.py --corporate-only

# RAG grounding evaluation & ablation
python experiments/rag/eval_corporate_rag.py
python experiments/rag/domain_rag_extractor.py

# Studio directly via Python (instead of run_gui.bat)
python experiments/run_gui.py
```

The canonical end-to-end command reference is `reproduce.md` at the repository root (venv setup, inventory audit, ASR benchmarking, RAG probe, LaTeX compilation, studio launch).

## Banking Domain-Adaptation Pipeline (optional)

Three-stage chain at the repo root:

1. `step1_transcribe_banking.py` — Whisper large-v3-turbo transcription of `.opus` audio (16 kHz, 30 s chunks) → transcripts + manifest
2. `step2_build_banking_dataset.py` — pairs transcripts against a curated concept knowledge base, generates instruction-response patterns, 90/10 train/val JSONL split (seed 42)
3. `step3_train_banking_14b_qlora.py` — QLoRA (4-bit NF4) fine-tuning of Qwen2.5-14B starting from the DPO adapter, with pre/post term-recall and Ateşman B1 benchmarks

See also: [[Architecture]] · [[Experiments and Benchmarks]] · [[HPC and SLURM]]