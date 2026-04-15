#!/bin/bash
# ============================================================================
# Run SAE feature analysis on Gemma-2-2B + Gemma-Scope.
#
# Prerequisites (run on login node BEFORE submitting):
#   python -c "
#   from transformers import AutoTokenizer, AutoModelForCausalLM
#   AutoTokenizer.from_pretrained('google/gemma-2-2b')
#   AutoModelForCausalLM.from_pretrained('google/gemma-2-2b')
#   "
#   python -c "
#   from huggingface_hub import snapshot_download
#   snapshot_download('google/gemma-scope-2b-pt-res',
#                     allow_patterns='layer_12/width_16k/*')
#   "
#
# Runtime estimate: ~20 min on GPU (Gemma-2-2B in bf16 ~5GB VRAM).
#
# Usage:
#   cd /home/it238/projects/lost-in-the-model
#   sbatch scripts/sae.sh
# ============================================================================

#SBATCH --time=0:45:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=24G
#SBATCH -J "sae"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "SLURM JOB ID:   $SLURM_JOB_ID"
echo "JOB NAME:       $SLURM_JOB_NAME"
echo "NODE:           $SLURM_JOB_NODELIST"
echo "GPUS ON NODE:   $SLURM_GPUS_ON_NODE"
echo "START TIME:     $(date)"
echo "========================================================="

export HF_HUB_OFFLINE=1

source .venv/bin/activate

echo ""
echo "--- Python and Torch diagnostics ---"
which python
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
echo "------------------------------------"

echo ""
echo "Running: python src/sae.py --layer 12"
python src/sae.py --layer 12

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
