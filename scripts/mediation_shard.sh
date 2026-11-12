#!/bin/bash
# Word-sharded resume of the causal-mediation alpha sweep. Each array task does
# words[k::N] of the not-yet-complete words, writing its own jsonl shard. Merge
# afterwards: cat base_clean + all shards -> canonical mediation_gen file.
#   sbatch --array=0-7 scripts/mediation_shard.sh
#SBATCH --time=0:40:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH -J "med_shard"
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --qos=cs
#SBATCH -x cs-1-2

N_SHARDS=8
ALPHAS="0 0.01 0.02 0.03 0.04 0.06 0.08"
RESUME="results/mediation_gen_base_clean.jsonl"
TAG="mediation_llama31-instruct.shard${SLURM_ARRAY_TASK_ID}"

echo "JOB $SLURM_JOB_ID  TASK $SLURM_ARRAY_TASK_ID/$N_SHARDS  NODE $SLURM_JOB_NODELIST  START $(date)"
export HF_HUB_OFFLINE=1
source .venv/bin/activate
python src/causal_mediation.py steer-gen \
    --limit 60 --alphas $ALPHAS \
    --shard "$SLURM_ARRAY_TASK_ID" --n-shards "$N_SHARDS" \
    --resume "$RESUME" --tag "$TAG"
echo "END $(date)"
