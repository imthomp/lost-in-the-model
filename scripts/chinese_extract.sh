#!/bin/bash
# ============================================================================
# Extract embeddings for Chinese untranslatable + control words.
# Runs Llama-3-8B and Aya Expanse on data/chinese_words.csv.
# Then runs chinese_analysis.py to compare Δ_L to litm-3 predictions.
#
# Usage:
#   cd /home/it238/projects/lost-in-the-model
#   sbatch scripts/chinese_extract.sh
# ============================================================================

#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=48G
#SBATCH -J "chinese_extract"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "START TIME: $(date)"
echo "JOB: $SLURM_JOB_NAME ($SLURM_JOB_ID)"
echo "NODE: $SLURMD_NODENAME"
echo "========================================================="

export HF_HUB_OFFLINE=1

source .venv/bin/activate

echo ""
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"

# extract_embeddings.py needs to know to use the Chinese word/sentence files.
# Pass --words-file and --sentences-file flags so it reads from the Chinese CSVs
# and writes to d_en_chinese_<safe>.csv.
echo ""
echo "Running: Llama-3-8B on Chinese words"
python src/extract_embeddings.py --model llama3 \
    --words-file data/chinese_words.csv \
    --sentences-file data/chinese_sentences.csv \
    --out-prefix chinese

echo ""
echo "Running: Aya Expanse on Chinese words"
python src/extract_embeddings.py --model aya \
    --words-file data/chinese_words.csv \
    --sentences-file data/chinese_sentences.csv \
    --out-prefix chinese

echo ""
echo "Running: python src/chinese_analysis.py --model both"
python src/chinese_analysis.py --model both

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
