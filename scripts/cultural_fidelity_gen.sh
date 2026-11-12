#!/bin/bash
# ============================================================================
# Cultural-fidelity GENERATION (Tier 2a, step 1). Generator is instruction-tuned.
#   sbatch scripts/cultural_fidelity_gen.sh llama31-instruct
#   sbatch scripts/cultural_fidelity_gen.sh aya-expanse
# Add a 3rd arg to pass --limit for a smoke test:
#   sbatch scripts/cultural_fidelity_gen.sh llama31-instruct 3
# ============================================================================

#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH -J "cult_gen"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

GEN="${1:-llama31-instruct}"
LIMIT_ARG=""
[ -n "$2" ] && LIMIT_ARG="--limit $2"

echo "========================================================="
echo "JOB ID: $SLURM_JOB_ID   NODE: $SLURM_JOB_NODELIST   START: $(date)"
echo "generator=$GEN $LIMIT_ARG"
echo "========================================================="
export HF_HUB_OFFLINE=1
source .venv/bin/activate
python src/cultural_fidelity_gen.py --generator "$GEN" $LIMIT_ARG
echo "END: $(date)"
