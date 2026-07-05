#!/bin/bash
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=48G
#SBATCH -J "nonemotional_embed"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "SLURM JOB ID:   $SLURM_JOB_ID"
echo "NODE:           $SLURM_JOB_NODELIST"
echo "START TIME:     $(date)"
echo "========================================================="

export HF_HUB_OFFLINE=1
source .venv/bin/activate

python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"

# Re-extract embeddings for llama3 (now includes nonemotional_universal category)
python src/extract_embeddings.py --model llama3

# Run per-layer stats (full 10k iterations, now with nonemotional_universal rows)
python src/stats.py --model llama3 --n-boot 10000 --n-perm 10000

echo "Done at $(date)"
