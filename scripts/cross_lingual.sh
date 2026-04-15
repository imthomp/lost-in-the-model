#!/bin/bash
#SBATCH --time=0:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH -J "cross_lingual"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "SLURM JOB ID:   $SLURM_JOB_ID"
echo "JOB NAME:       $SLURM_JOB_NAME"
echo "NODE:           $SLURM_JOB_NODELIST"
echo "GPUS ON NODE:   $SLURM_GPUS_ON_NODE"
echo "START TIME:     $(date)"
echo "========================================================="

export HF_HUB_OFFLINE=1
source .venv/bin/activate

echo ""
echo "--- Python and Torch diagnostics ---"
which python
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
echo "------------------------------------"

MODEL_ARG=""
if [ -n "$1" ] && [ "$1" = "--model" ] && [ -n "$2" ]; then
    MODEL_ARG="--model $2"
fi

echo ""
echo "Running: python src/cross_lingual.py $MODEL_ARG"
python src/cross_lingual.py $MODEL_ARG

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
