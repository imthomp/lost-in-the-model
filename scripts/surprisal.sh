#!/bin/bash
#SBATCH --time=1:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=48G
#SBATCH -J "surprisal"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "SLURM JOB ID:   $SLURM_JOB_ID"
echo "START TIME:     $(date)"
echo "========================================================="

export HF_HUB_OFFLINE=1
source .venv/bin/activate

echo ""
echo "Running: python src/surprisal.py --model all"
python src/surprisal.py --model all

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
