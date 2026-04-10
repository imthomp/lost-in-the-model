#!/bin/bash
# ============================================================================
# Activation patching pipeline for RQ2.
#
# Usage:
#   cd /home/it238/projects/lost-in-the-model
#   sbatch scripts/patch.sh
#
# Optional: run only one model
#   sbatch scripts/patch.sh --model mbert
#   sbatch scripts/patch.sh --model xlmr
# ============================================================================

#SBATCH --time=0:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH -J "patch"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "SLURM JOB ID:   $SLURM_JOB_ID"
echo "JOB NAME:       $SLURM_JOB_NAME"
echo "NODE:           $SLURM_JOB_NODELIST"
echo "GPUS ON NODE:   $SLURM_GPUS_ON_NODE"
echo "START TIME:     $(date)"
echo "========================================================="

# Offline mode required on compute nodes
export HF_HUB_OFFLINE=1

# Activate project venv
source .venv/bin/activate

echo ""
echo "--- Python and Torch diagnostics ---"
which python
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
echo "------------------------------------"

# Accept optional --model argument passed via sbatch extra args
MODEL_ARG=""
if [ -n "$1" ] && [ "$1" = "--model" ] && [ -n "$2" ]; then
    MODEL_ARG="--model $2"
fi

echo ""
echo "Running: python src/patch.py $MODEL_ARG"
python src/patch.py $MODEL_ARG

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
