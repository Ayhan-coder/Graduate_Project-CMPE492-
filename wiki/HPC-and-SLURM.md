# HPC and SLURM

Large-scale training and benchmarking runs on the **Boğaziçi University HPC cluster** (with additional support from the SSB / TÜBİTAK BİLGEM **EVREN** platform). All HPC entry points are organized under **`hpc/scripts/`** (`run_hpc_*.py`, `train_hpc_14b_dpo.py`) paired with Slurm job definitions in **`hpc/slurm/`** (`submit_*.sbatch`), while report aggregation helpers live in **`scripts/report_tools/`**.

## Script Layers

| Layer | Examples | What it does |
|---|---|---|
| **Fine-tuning / SFT** | `run_hpc_kumru_sft.py`, `train_hpc_14b_dpo.py`, `run_hpc_trendyol_sft.py`, `run_hpc_model_merge.py` | NF4/INT8 quantized loading (`BitsAndBytesConfig`), PEFT LoRA adapters, custom gradient-accumulation training loops |
| **Evaluation benchmarks** | `run_hpc_hallucination_bench.py`, `run_hpc_calibration_ece.py`, `run_hpc_bloom_taxonomy.py`, `run_hpc_kg_bench.py`, `run_hpc_quantization_bench.py`, … | Fixed prompts, `model.generate()` under `no_grad`, JSON parsing, P/R/F1 or domain metrics → per-model JSON report in `experiments/outputs/` |
| **Hardware profiling** | `run_hpc_inference_profiling.py`, `test_gpu_probe.py` | TTFT, throughput, peak VRAM, KV-cache size via `torch.cuda.Event` |
| **Report aggregation** | `update_latex_report.py`, `update_md_report.py`, `print_grand_comparison.py`, … | Read JSON reports and regenerate LaTeX/Markdown tables for the thesis |

Dependency direction is one-way: **training → evaluation → reporting**, communicating exclusively through JSON artifacts in `experiments/outputs/`.

## SLURM Job Conventions

Each `.sbatch` is self-contained:

1. SLURM directives: `--container-image='nvcr.io#nvidia/pytorch:23.10-py3'`, `--gpus=1`, `--cpus-per-gpu=8`, `--mem-per-gpu=44G`, plus job name / time / output.
2. Header echo: `$SLURM_JOB_ID`, hostname, date, `nvidia-smi`.
3. Runtime bootstrap: install pre-built wheels from `~/wheels_clean/*.whl` into `/tmp/site-packages` (`pip install --target … --no-deps`), set `HF_HOME`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `PYTHONUNBUFFERED=1`.
4. Launch: `python3 -u run_hpc_*.py` (single-stage) or chained scripts inside one job (multi-stage pipelines, e.g. `submit_banking_pipeline.sbatch`, `submit_pipeline_3jobs.sbatch`). Some jobs use `enroot` containers in `/dev/shm`.

```bash
# On the cluster login node
sbatch submit_dpo_14b.sbatch
squeue -u $USER
tail -f <job-output-file>
```

## Model Family

- **Kumru-2B** — small Turkish baseline (SFT)
- **Trendyol-8B** — mid-size Turkish model (SFT)
- **EduTerm-14B** — Qwen2.5-14B-based tutor, DPO-trained (the main evaluated model)

> Cluster paths (wheel cache, HF cache) are user-specific; adjust them to your own cluster home before submitting.

See also: [[Experiments and Benchmarks]] · [[Architecture]]