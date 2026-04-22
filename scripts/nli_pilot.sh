#!/bin/bash
#SBATCH --time=0:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH -J "nli_pilot"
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
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
echo "------------------------------------"

echo ""
echo "Running: python src/nli_pilot.py"
python src/nli_pilot.py

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
