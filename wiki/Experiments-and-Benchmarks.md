# Experiments and Benchmarks

The `experiments/` directory is the canonical evaluation kit. Top-level CLI entry points read JSONL manifests from `data/` and write timestamped JSONL + `.meta.json` records to `outputs/`.

## Layout

| Component | Role |
|---|---|
| `run_asr.py`, `run_llm.py`, `run_ablation.py`, `benchmark_*.py`, `eval_*.py` | Primary benchmark commands |
| `metrics.py`, `gold_io.py`, `prompt_strategies.py`, `evren_llm.py` | Shared helpers (WER, CER, RTF, Flesch, Ateşman, Cohen's kappa) |
| `gui/` | FastAPI studio: `server.py` + `pipeline.py`, `learner.py`, `exam.py`, `manimator.py`, `socratic.py` |
| `finetune/` | PEFT/LoRA/DPO training scripts, datasets, checkpoints |
| `rag/` | Hybrid BM25/TF-IDF RRF retriever & prerequisite DAG verifier |
| `simulation/` | SLURM-driven large-scale experiment helpers (entry points `run_hpc_*.py` live at the repo root — see [[HPC and SLURM]]) |
| `data/` | `data_inventory.json` (40 clips: 20 TR, 20 EN), gold terms, `DATASET_CARD.md` |
| `tests/` | Unit & validation tests |

## Corpus

40 videos across 12 disciplines (5 subject groups), split evenly TR/EN, ~10.1 hours total. Seven lectures have human reference transcripts (3 TR, 4 EN); an eighth was added for the noise test.

## Final ASR Results (Seven Reference Lectures)

WER (%) with 95% CI from 10,000 bootstrap samples:

| Model | Turkish | English |
|---|:---:|:---:|
| **Whisper Large-v3** | **2.1** | **1.0** |
| Whisper Large-v3 Turbo | 3.7 | 1.1 |
| Whisper Medium | 4.9 | 1.1 |
| Qwen3-ASR | 13.4 | 2.1 |
| Nemotron | 21.4 | 3.5 |

- Turbo: 5.7× faster (0.033 s per second of audio); WER difference vs. Large-v3 inconclusive (p = 0.438).
- Energy-based VAD raised Turkish WER from 2.1% to 4.1% for Large-v3.
- In a 0%–40% synthetic WER sweep with Qwen 3.5 4B, term F1 dropped from 100% to 45.8% (TR) and 60.4% (EN), showing higher Turkish sensitivity.

## Term Extraction & Faithfulness

146 reference terms across five lectures; 48 adversarial retrieval cases:

| Model | Term F1 | Faithful |
|---|:---:|:---:|
| **EduTerm 14B DPO** | **47.55%** | **95.83%** |
| Bilge 27B Translate | 29.38% | 91.67% |
| Kumru 2B | 6.29% | 77.08% |
| Bilge 9B Base | 0.00% | 56.25% |

## Blinded Human Evaluation (49 Participants)

- Main Turkish cohort (n = 34): DPO tutor preferred in **42 of 52 decisive votes (80.8%)**; clarity 4.15/5; quiz average 72.6%.
- Pilot (n = 9): 18 vs. 7 votes for DPO. English speakers (n = 6): clarity 4.61/5.
- Immediate responses only; long-term retention is future work.

## Reliability, Efficiency & Learning Paths

- 7B screening blocked 97.92% of multi-turn attacks; cloud GPU use −63.96%.
- mmBERT screening: 96.30% combined F1, 12.61 ms/query, 2.35 GB VRAM.
- Qwen 3.5 4B (4-bit) local on 8 GB GPU: 51.08% term F1; all seven Manim videos rendered (5/5 first-pass).
- 33 prerequisite graphs; 118 terms, 19 missing prerequisites flagged in 8.4 min (A40); 57.6% of explanations in CEFR B1; corporate grounding 17/28 terms (60.7%).

## Methodology Disclosures

- All WER/CER computed against human-corrected references; English-only legacy models marked uncomputed, not masked.
- Domain RAG grounding uses surface-mention verification; synthetic KB-derived queries are non-citable as general accuracy (circularity).
- VRAM/latency figures are physical GPU measurements; unmeasured edge profiles are labeled *Design Projections*.

See also: [[HPC and SLURM]] · [[Getting Started]]