#!/bin/bash
#SBATCH --time=0:10:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=4G
#SBATCH -J "freq_confound"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "SLURM JOB ID:   $SLURM_JOB_ID"
echo "START TIME:     $(date)"
echo "========================================================="

export HF_HUB_OFFLINE=1
source .venv/bin/activate

echo ""
echo "Running: python src/freq_confound.py --model all --layer 6"
python src/freq_confound.py --model all --layer 6

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
