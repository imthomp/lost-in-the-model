#!/bin/bash
#SBATCH --time=3:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH -J "extract_new_words"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "SLURM JOB ID:   $SLURM_JOB_ID"
echo "START TIME:     $(date)"
echo "========================================================="

export HF_HUB_OFFLINE=1
source .venv/bin/activate

echo ""
echo "Step 1: Extract embeddings for all models (includes new yo/qu words)"
python src/extract_embeddings.py --model all

echo ""
echo "Step 2: Recompute stats for mBERT, XLM-R, Llama-3"
python src/stats.py --model mbert
python src/stats.py --model xlmr
python src/stats.py --model llama3

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
