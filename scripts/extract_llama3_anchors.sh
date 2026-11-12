#!/bin/bash
#SBATCH --time=2:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH -J "extract_llama3_anchors"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "SLURM JOB ID:   $SLURM_JOB_ID"
echo "START TIME:     $(date)"
echo "========================================================="

export HF_HUB_OFFLINE=1
source .venv/bin/activate

echo ""
echo "Extracting Llama-3-8B embeddings + anchor embeddings"
python src/extract_embeddings.py --model llama3

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
