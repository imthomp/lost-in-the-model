#!/bin/bash
# ============================================================================
# Cultural-fidelity JUDGE (Tier 2a, step 2). Strong different-family judge.
#   sbatch scripts/cultural_fidelity_judge.sh llama31-instruct
#   sbatch scripts/cultural_fidelity_judge.sh aya-expanse
# Requests 2 GPUs for 72B bf16; if bitsandbytes is installed the script uses
# 4-bit and 1 GPU is enough (you can drop --gpus to 1).
# ============================================================================

#SBATCH --time=3:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=48G
#SBATCH -J "cult_judge"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

GEN_TAG="${1:-llama31-instruct}"
JUDGE="${2:-Qwen/Qwen2.5-32B-Instruct}"

echo "========================================================="
echo "JOB ID: $SLURM_JOB_ID   NODE: $SLURM_JOB_NODELIST   START: $(date)"
echo "gen_tag=$GEN_TAG  judge=$JUDGE"
echo "========================================================="
export HF_HUB_OFFLINE=1
source .venv/bin/activate
python src/cultural_fidelity_judge.py --gen-tag "$GEN_TAG" --judge "$JUDGE"
echo "END: $(date)"
