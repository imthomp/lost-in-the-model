#!/bin/bash
# Span-correct re-extraction (data/target_spans.csv; no whole-sentence fallback).
# Usage: sbatch [--gpus=N --mem=M] scripts/extract_spanfix.sh <model_key> [extra args]
#SBATCH --time=2:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=48G
#SBATCH --qos=cs
#SBATCH -J "spanfix"
#SBATCH --output=logs/%x_%j.out

echo "JOB $SLURM_JOB_ID  NODE $SLURM_JOB_NODELIST  START $(date)  ARGS: $@"
export HF_HUB_OFFLINE=1
source .venv/bin/activate
python src/build_target_spans.py || exit 1
python src/extract_embeddings.py --model "$@"
echo "END $(date)"
