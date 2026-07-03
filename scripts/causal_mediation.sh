#!/bin/bash
# ============================================================================
# Causal mediation (Tier 2c): steer output-prep flattening during generation,
# record measured d_en, save steered generations for judging.
#   sbatch scripts/causal_mediation.sh            # default: 40 words, alphas 0 .04 .08
#   sbatch scripts/causal_mediation.sh 60 "0 0.03 0.06 0.1"
# Then judge:   sbatch scripts/cultural_fidelity_judge.sh mediation_llama31-instruct
# Then analyze: python src/causal_mediation.py mediate
# ============================================================================

#SBATCH --time=3:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH -J "mediation"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

LIMIT="${1:-40}"
ALPHAS="${2:-0 0.04 0.08}"

echo "JOB $SLURM_JOB_ID  NODE $SLURM_JOB_NODELIST  START $(date)"
echo "limit=$LIMIT  alphas=$ALPHAS"
export HF_HUB_OFFLINE=1
source .venv/bin/activate
python src/causal_mediation.py steer-gen --limit "$LIMIT" --alphas $ALPHAS
echo "END $(date)"
