#!/bin/bash
# ============================================================================
# Per-token Llama-Scope SAE on Llama-3.1-8B at output-prep layer L26.
#   sbatch scripts/sae_pertoken.sh        # default layer 26
#   sbatch scripts/sae_pertoken.sh 2      # a middle/early layer for contrast
# ============================================================================

#SBATCH --time=1:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH -J "sae_pertoken"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

LAYER="${1:-26}"
echo "JOB $SLURM_JOB_ID  NODE $SLURM_JOB_NODELIST  START $(date)  layer=$LAYER"
export HF_HUB_OFFLINE=1
source .venv/bin/activate
python src/sae_pertoken.py --layer "$LAYER"
echo "END $(date)"
