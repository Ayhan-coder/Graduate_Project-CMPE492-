#!/bin/bash
#SBATCH --job-name=exp59-modernbert
#SBATCH --container-image='nvcr.io#nvidia/pytorch:23.10-py3'
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem-per-gpu=32G
#SBATCH --time=00:45:00
#SBATCH --output=/users/ali.gunder/eduterm-hybrid-sim/slurm-%j.out

set -euo pipefail
export PYTHONPATH=/users/ali.gunder/eduterm-hybrid-sim
export HF_HOME=/tmp/hf_cache_exp59
export UV_CACHE_DIR=/tmp/uv_cache_exp59
export UV_PYTHON_INSTALL_DIR=/tmp/uv_py_exp59
export TRITON_CACHE_DIR=/tmp/triton_cache_exp59
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p /tmp/triton_cache_exp59
trap 'rm -rf /tmp/hf_cache_exp59 /tmp/uv_cache_exp59 /tmp/uv_py_exp59 /tmp/venv311_exp59 /tmp/uv_pkg_exp59 /tmp/triton_cache_exp59' EXIT

mkdir -p /tmp/uv_pkg_exp59
pip install --no-cache-dir --target=/tmp/uv_pkg_exp59 uv
PYTHONPATH=/tmp/uv_pkg_exp59 python3 -m uv venv --python 3.11 /tmp/venv311_exp59
PYTHONPATH=/tmp/uv_pkg_exp59 python3 -m uv pip install --python /tmp/venv311_exp59/bin/python --no-cache --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
PYTHONPATH=/tmp/uv_pkg_exp59 python3 -m uv pip install --python /tmp/venv311_exp59/bin/python --no-cache "numpy<2" "transformers>=4.48.0" huggingface-hub tokenizers safetensors accelerate peft bitsandbytes setuptools

cd /users/ali.gunder/eduterm-hybrid-sim
/tmp/venv311_exp59/bin/python -u -c "import torch, transformers; print('PREFLIGHT:', torch.__version__, 'cuda=', torch.cuda.is_available(), 'tf=', transformers.__version__); assert torch.cuda.is_available()"
/tmp/venv311_exp59/bin/python -u run_hpc_exp59_modernbert_gatekeeper.py
echo "Exp 59 Finished at $(date)"
