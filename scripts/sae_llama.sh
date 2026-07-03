#!/bin/bash
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH -J "sae_llama"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "SLURM JOB ID:   $SLURM_JOB_ID"
echo "START TIME:     $(date)"
echo "========================================================="

export HF_HUB_OFFLINE=1
source .venv/bin/activate

echo ""
# Layer 2 (0-indexed) = stats L3 (1-indexed): d=-0.374, p<0.0001
# Third transformer block: still strong Δ_L, deeper semantic content than L0
echo "Running: python src/sae_llama.py --layer 2 --top-k 20 --n-diff 50"
python src/sae_llama.py --layer 2 --top-k 20 --n-diff 50

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
