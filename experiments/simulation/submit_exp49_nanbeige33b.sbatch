#!/bin/bash
#SBATCH --job-name=exp49-nanbeige33
#SBATCH --container-image='nvcr.io#nvidia/pytorch:23.10-py3'
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=120G
#SBATCH --time=06:00:00
#SBATCH --output=/users/ali.gunder/eduterm-hybrid-sim/slurm-%j.out

mkdir -p /tmp/site-packages
export PYTHONPATH=/tmp/site-packages:/users/ali.gunder/eduterm-hybrid-sim:$PYTHONPATH
pip install --target=/tmp/site-packages --no-deps /users/ali.gunder/wheels_clean/*.whl

export HF_HOME=/tmp/hf_cache_exp49
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
trap 'rm -rf /tmp/models_exp49 /tmp/hf_cache_exp49' EXIT

cd /users/ali.gunder/eduterm-hybrid-sim
python3 -u run_hpc_nanbeige33b_benchmark.py
echo "Exp 49 Finished at $(date)"
