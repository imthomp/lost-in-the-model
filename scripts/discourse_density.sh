#!/bin/bash
# ============================================================================
# Discourse density: query Wikipedia pageviews + wordfreq for all words,
# then run mixed-model + thin/protected split stats.
# CPU-only, ~30 min (network I/O bound).
#
# Usage:
#   cd /home/it238/projects/lost-in-the-model
#   sbatch scripts/discourse_density.sh
# ============================================================================

#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=4G
#SBATCH -J "discourse_density"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "START TIME: $(date)"
echo "JOB: $SLURM_JOB_NAME ($SLURM_JOB_ID)"
echo "NODE: $SLURMD_NODENAME"
echo "========================================================="

source .venv/bin/activate

echo ""
echo "Running: python src/discourse_density.py"
python src/discourse_density.py

echo ""
echo "Running: python src/discourse_density_stats.py"
python src/discourse_density_stats.py

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
