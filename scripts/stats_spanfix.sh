#!/bin/bash
# Full CPU re-analysis on span-corrected embeddings.
#SBATCH --time=6:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=m9
#SBATCH -J "stats_spanfix"
#SBATCH --output=logs/%x_%j.out
echo "START $(date)"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
source .venv/bin/activate
run() { echo; echo "=================== $* ($(date +%T))"; "$@" && echo "OK: $*" || echo "FAILED($?): $*"; }
run python src/stats.py --model all --n-boot 10000 --n-perm 10000
run python src/fdr_correction.py
run python src/stats_matched.py --model all --sweep
run python src/sensitivity_matched.py
run python src/equivalence_tests.py
run python src/probe_heldout.py --model all
run python src/probe_ablation.py --model meta-llama_Llama-3.1-8B --layer 26
run python src/chinese_analysis.py --model both
run python src/nonemotional_stats.py
echo "END $(date)"
