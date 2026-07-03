#!/bin/bash
# ============================================================================
# BLEnD downstream consequence test: baseline vs anti_flatten steering on
# BLEnD short-answer cultural-knowledge QA (all 16 cultures, English prompts),
# scored against human annotations. Plus the Δ_L vs accuracy correlation.
#   sbatch scripts/blend_eval.sh                 # default: 100 q/country, alphas .04 .08
#   sbatch scripts/blend_eval.sh 150 "0.04 0.08 0.12"
# Outputs: results/blend_steer_llama31.csv, blend_correlation_llama31.csv,
#          blend_gen_llama31.jsonl
# ============================================================================

#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH -J "blend"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

NPC="${1:-100}"
ALPHAS="${2:-0.04 0.08}"
shift 2 2>/dev/null
EXTRA="$@"   # e.g. --gen-only --tag llama31_clean

echo "JOB $SLURM_JOB_ID  NODE $SLURM_JOB_NODELIST  START $(date)"
echo "n_per_country=$NPC  alphas=$ALPHAS  extra=$EXTRA"
export HF_HUB_OFFLINE=1
source .venv/bin/activate
python src/blend_eval.py --n-per-country "$NPC" --alphas $ALPHAS $EXTRA
echo "END $(date)"
