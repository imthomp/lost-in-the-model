#!/bin/bash
# ============================================================================
# Held-out probing with Hewitt-Liang control task + selectivity.
# Replaces the train-acc=1.0 reporting; runs on existing embeddings_*.npz.
# No GPU required — CPU-only job, ~10 min.
#
# Usage:
#   cd /home/it238/projects/lost-in-the-model
#   sbatch scripts/probe_heldout.sh
# ============================================================================

#SBATCH --time=0:20:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=8G
#SBATCH -J "probe_heldout"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "SLURM JOB ID:   $SLURM_JOB_ID"
echo "JOB NAME:       $SLURM_JOB_NAME"
echo "NODE:           $SLURM_JOB_NODELIST"
echo "START TIME:     $(date)"
echo "========================================================="
export HF_HUB_OFFLINE=1
source .venv/bin/activate
echo ""
echo "Running: python src/probe_heldout.py --model all"
python src/probe_heldout.py --model all
echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
