#!/bin/bash
# ============================================================================
# Nonlinear probing (RBF-SVM + MLP) across all 32 Llama-3-8B layers.
# CPU-only, ~2h (cross-validation with sklearn).
#
# Usage:
#   cd /home/it238/projects/lost-in-the-model
#   sbatch scripts/probe_nonlinear.sh
# ============================================================================

#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH -J "probe_nonlinear"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "START TIME: $(date)"
echo "JOB: $SLURM_JOB_NAME ($SLURM_JOB_ID)"
echo "NODE: $SLURMD_NODENAME"
echo "========================================================="

source .venv/bin/activate

echo ""
echo "Running: python src/probe_nonlinear.py"
python src/probe_nonlinear.py

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
