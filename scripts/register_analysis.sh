#!/bin/bash
# ============================================================================
# Extract embeddings for register-marking words and analyse profile flatness.
# Tests litm-1 run2 prediction: register words should show flat Δ_L profile
# (not the bipartite U-shape of untranslatables).
#
# Usage:
#   cd /home/it238/projects/lost-in-the-model
#   sbatch scripts/register_analysis.sh
# ============================================================================

#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=48G
#SBATCH -J "register_analysis"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "START TIME: $(date)"
echo "JOB: $SLURM_JOB_NAME ($SLURM_JOB_ID)"
echo "NODE: $SLURMD_NODENAME"
echo "========================================================="

export HF_HUB_OFFLINE=1

source .venv/bin/activate

echo ""
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"

echo ""
echo "Running: register_analysis.py (extract + analyse, Llama-3-8B)"
python src/register_analysis.py --model llama3

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
