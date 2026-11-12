#!/bin/bash
# ============================================================================
# Generate paired (baseline / anti-flatten steered) cultural fidelity outputs
# for human A/B evaluation.  Uses Llama-3.1-8B-Instruct + existing steering.
#
# Usage:
#   cd /home/it238/projects/lost-in-the-model
#   sbatch scripts/steered_gen.sh
# ============================================================================

#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=48G
#SBATCH -J "steered_gen"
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
echo "Running: python src/generate_steered_outputs.py"
python src/generate_steered_outputs.py

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
