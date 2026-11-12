#!/bin/bash
# ============================================================================
# Per-language Delta_L on a length+frequency-MATCHED subset (primary), plus a
# within-language covariate-adjusted mixed model (strictest confound control).
# Runs on existing d_en_*.csv + wordfreq. No GPU — CPU-only, ~5 min.
#
# Usage:
#   cd /home/it238/projects/lost-in-the-model
#   sbatch scripts/stats_matched.sh
# ============================================================================

#SBATCH --time=0:20:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=8G
#SBATCH -J "stats_matched"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "SLURM JOB ID:   $SLURM_JOB_ID"
echo "NODE:           $SLURM_JOB_NODELIST"
echo "START TIME:     $(date)"
echo "========================================================="
export HF_HUB_OFFLINE=1
source .venv/bin/activate
echo ""
echo "Running: python src/stats_matched.py --model all --sweep"
python src/stats_matched.py --model all --sweep
echo ""
echo "END TIME: $(date)"
