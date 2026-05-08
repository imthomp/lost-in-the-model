#!/bin/bash
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH -J "lora"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "SLURM JOB ID:   $SLURM_JOB_ID"
echo "START TIME:     $(date)"
echo "========================================================="

export HF_HUB_OFFLINE=1
source .venv/bin/activate

echo ""
echo "--- Python and Torch diagnostics ---"
which python
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
echo "------------------------------------"

echo ""
echo "Running: python src/lora_intervention.py --epochs 3 --rank 8"
python src/lora_intervention.py --epochs 3 --rank 8

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
