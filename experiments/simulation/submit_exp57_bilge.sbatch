#!/bin/bash
#SBATCH --job-name=exp57-bilge
#SBATCH --container-image='nvcr.io#nvidia/pytorch:23.10-py3'
#SBATCH --container-mount-home
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=128G
#SBATCH --time=05:00:00
#SBATCH --output=slurm-exp57-%j.out

set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit Exp 57 from the project root}"
test -r experiments/eval/run_exp57_bilge.py

# Submit from the project root. A licensed Hugging Face login is needed only
# for weights that are missing from the account's existing model cache.
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

task=${1:?Usage: sbatch experiments/simulation/submit_exp57_bilge.sbatch ate|translation [--download]}
case "$task" in
    ate|translation) ;;
    *) echo "Choose ate or translation." >&2; exit 2 ;;
esac
shift

if [[ -n "${EXP57_PYTHON:-}" ]]; then
    python_exec=$EXP57_PYTHON
else
    job_env=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/eduterm-exp57-${SLURM_JOB_ID}.XXXXXX")
    export UV_CACHE_DIR="$job_env/uv-cache"
    export UV_PYTHON_INSTALL_DIR="$job_env/uv-python"
    python3 -m pip install --no-cache-dir --target="$job_env/bootstrap" uv
    uv=(env "PYTHONPATH=$job_env/bootstrap" python3 -m uv)
    "${uv[@]}" venv --python 3.11 "$job_env/venv"
    python_exec="$job_env/venv/bin/python"
    "${uv[@]}" pip install --python "$python_exec" --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
    "${uv[@]}" pip install --python "$python_exec" \
        'transformers>=5.0,<6' 'huggingface-hub>=1.0' accelerate bitsandbytes sacrebleu
fi

"$python_exec" -m experiments.eval.run_exp57_bilge "$task" "$@" \
    --output "experiments/outputs/exp57_bilge_hpc_${task}_${SLURM_JOB_ID}.json"
