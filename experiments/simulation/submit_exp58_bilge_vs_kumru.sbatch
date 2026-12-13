#!/bin/bash
#SBATCH --job-name=exp58-bilge-kumru
#SBATCH --container-image='nvcr.io#nvidia/pytorch:23.10-py3'
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=128G
#SBATCH --time=04:00:00
#SBATCH --output=/users/ali.gunder/eduterm-hybrid-sim/slurm-%j.out

set -euo pipefail
export PYTHONPATH=/users/ali.gunder/eduterm-hybrid-sim
export HF_HOME=/tmp/hf_cache_exp58
export UV_CACHE_DIR=/tmp/uv_cache_exp58
export UV_PYTHON_INSTALL_DIR=/tmp/uv_py_exp58
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=/tmp/triton_cache_exp58
mkdir -p /tmp/triton_cache_exp58
if [ -f /users/ali.gunder/.cache/huggingface/token ]; then
  export HF_TOKEN="$(cat /users/ali.gunder/.cache/huggingface/token | tr -d '\r\n')"
fi
trap 'rm -rf /tmp/models_exp58 /tmp/hf_cache_exp58 /tmp/uv_cache_exp58 /tmp/uv_py_exp58 /tmp/venv311_exp58 /tmp/uv_pkg_exp58 /tmp/triton_cache_exp58' EXIT

mkdir -p /tmp/uv_pkg_exp58
pip install --no-cache-dir --target=/tmp/uv_pkg_exp58 uv
PYTHONPATH=/tmp/uv_pkg_exp58 python3 -m uv venv --python 3.11 /tmp/venv311_exp58
PYTHONPATH=/tmp/uv_pkg_exp58 python3 -m uv pip install --python /tmp/venv311_exp58/bin/python --no-cache --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
PYTHONPATH=/tmp/uv_pkg_exp58 python3 -m uv pip install --python /tmp/venv311_exp58/bin/python --no-cache "numpy<2" "transformers>=5.27.0" huggingface-hub tokenizers safetensors accelerate bitsandbytes peft soxr scipy setuptools

cd /users/ali.gunder/eduterm-hybrid-sim
/tmp/venv311_exp58/bin/python -u -c "import torch, transformers, bitsandbytes, os; print('PREFLIGHT:', torch.__version__, 'cuda=', torch.cuda.is_available(), 'tf=', transformers.__version__, 'hf_tok=', bool(os.environ.get('HF_TOKEN'))); assert torch.cuda.is_available()"
/tmp/venv311_exp58/bin/python -u run_hpc_exp58_bilge_vs_kumru.py
echo "Exp 58 Finished at $(date)"
