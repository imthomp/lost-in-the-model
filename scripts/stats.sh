#!/bin/bash
# ============================================================================
# Run statistical significance tests on existing d_en results.
# No GPU required — CPU-only job, ~5 min.
#
# Usage:
#   cd /home/it238/projects/lost-in-the-model
#   sbatch scripts/stats.sh
# ============================================================================

#SBATCH --time=0:15:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=8G
#SBATCH -J "stats"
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
echo "--- Python diagnostics ---"
which python
python -c "import numpy; print('NumPy:', numpy.__version__)"
echo "--------------------------"

echo ""
echo "Running: python src/stats.py --model both"
python src/stats.py --model both

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
