#!/bin/bash
#SBATCH --time=2:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH -J "llama31_extract"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "SLURM JOB ID:   $SLURM_JOB_ID"
echo "START TIME:     $(date)"
echo "========================================================="

export HF_HUB_OFFLINE=1
source .venv/bin/activate

echo ""
echo "Step 1: Extract embeddings for Llama-3.1-8B"
python src/extract_embeddings.py --model llama31

echo ""
echo "Step 2: Statistical analysis"
python src/stats.py --model llama31 --n-boot 10000 --n-perm 10000

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
