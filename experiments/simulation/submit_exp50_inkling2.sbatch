#!/bin/bash
#SBATCH --job-name=exp50-inkling2
#SBATCH --container-image='nvcr.io#nvidia/pytorch:23.10-py3'
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=96G
#SBATCH --time=02:00:00
#SBATCH --output=/users/ali.gunder/eduterm-hybrid-sim/slurm-%j.out

mkdir -p /tmp/site-packages-inkling
export PYTHONPATH=/tmp/site-packages-inkling:/users/ali.gunder/eduterm-hybrid-sim:$PYTHONPATH
pip install --target=/tmp/site-packages-inkling --no-deps /users/ali.gunder/wheels_clean/*.whl
pip install --target=/tmp/site-packages-inkling --upgrade "numpy<2" bitsandbytes peft transformers huggingface-hub tokenizers safetensors accelerate

export HF_HOME=/tmp/hf_cache_exp50
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
trap 'rm -rf /tmp/models_exp50 /tmp/hf_cache_exp50' EXIT

cd /users/ali.gunder/eduterm-hybrid-sim
python3 -u run_hpc_inkling2_mini_benchmark.py
echo "Exp 50 Finished at $(date)"
