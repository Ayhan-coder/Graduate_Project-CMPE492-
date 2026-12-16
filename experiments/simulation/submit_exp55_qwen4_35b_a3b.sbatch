#!/bin/bash
#SBATCH --job-name=exp55-qwen4-35b
#SBATCH --container-image='nvcr.io#nvidia/pytorch:23.10-py3'
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=200G
#SBATCH --time=05:00:00
#SBATCH --output=/users/ali.gunder/eduterm-hybrid-sim/slurm-%j.out

set -euo pipefail
export PYTHONPATH=/users/ali.gunder/eduterm-hybrid-sim
export HF_HOME=/tmp/hf_cache_exp55
export UV_CACHE_DIR=/tmp/uv_cache_exp55
export UV_PYTHON_INSTALL_DIR=/tmp/uv_py_exp55
export TRITON_CACHE_DIR=/tmp/triton_cache_exp55
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
mkdir -p /tmp/triton_cache_exp55
trap 'rm -rf /tmp/models_exp55 /tmp/hf_cache_exp55 /tmp/uv_cache_exp55 /tmp/uv_py_exp55 /tmp/venv311_exp55 /tmp/uv_pkg_exp55 /tmp/triton_cache_exp55' EXIT

mkdir -p /tmp/uv_pkg_exp55
pip install --no-cache-dir --target=/tmp/uv_pkg_exp55 uv
PYTHONPATH=/tmp/uv_pkg_exp55 python3 -m uv venv --python 3.11 /tmp/venv311_exp55
PYTHONPATH=/tmp/uv_pkg_exp55 python3 -m uv pip install --python /tmp/venv311_exp55/bin/python --no-cache --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
PYTHONPATH=/tmp/uv_pkg_exp55 python3 -m uv pip install --python /tmp/venv311_exp55/bin/python --no-cache "numpy<2" "transformers>=5.27.0" huggingface-hub tokenizers safetensors accelerate bitsandbytes peft soxr scipy tiktoken xgrammar setuptools

cd /users/ali.gunder/eduterm-hybrid-sim
/tmp/venv311_exp55/bin/python -u -c "import torch, transformers, bitsandbytes, peft, tiktoken; print('PREFLIGHT:', torch.__version__, 'cuda=', torch.cuda.is_available(), 'tf=', transformers.__version__); assert torch.cuda.is_available()"
/tmp/venv311_exp55/bin/python -u run_hpc_exp55_qwen4_35b_a3b.py
echo "Exp 55 Finished at $(date)"
