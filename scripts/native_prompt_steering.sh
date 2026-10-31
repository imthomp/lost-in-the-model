#!/bin/bash
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH -J "native_prompt"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=matrix
#SBATCH --partition=dw

echo "JOB $SLURM_JOB_ID  NODE $SLURM_JOB_NODELIST  START $(date)"
export HF_HUB_OFFLINE=1
source .venv/bin/activate
python src/native_prompt_steering.py
echo "END $(date)"
