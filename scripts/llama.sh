#!/bin/bash
# ============================================================================
# Extract Llama-3-8B embeddings for the full word list.
#
# Llama-3-8B in fp16 requires ~16GB VRAM; request a full A100 or equivalent.
# Runtime estimate: ~30–45 min for 124 words × 32 layers.
#
# Usage:
#   cd /home/it238/projects/lost-in-the-model
#   sbatch scripts/llama.sh
# ============================================================================

#SBATCH --time=1:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=1
#SBATCH --mem=48G
#SBATCH -J "llama3"
#SBATCH --output=logs/%x_%j.out
#SBATCH --qos=cs

echo "========================================================="
echo "SLURM JOB ID:   $SLURM_JOB_ID"
echo "JOB NAME:       $SLURM_JOB_NAME"
echo "NODE:           $SLURM_JOB_NODELIST"
echo "GPUS ON NODE:   $SLURM_GPUS_ON_NODE"
echo "START TIME:     $(date)"
echo "========================================================="

# Offline mode required on compute nodes
export HF_HUB_OFFLINE=1

# Activate project venv
source .venv/bin/activate

echo ""
echo "--- Python and Torch diagnostics ---"
which python
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
python -c "import torch; [print(f'  GPU {i}: {torch.cuda.get_device_name(i)}, {torch.cuda.get_device_properties(i).total_memory//1024**3}GB') for i in range(torch.cuda.device_count())]"
echo "------------------------------------"

echo ""
echo "Running: python src/extract_embeddings.py --model llama3"
python src/extract_embeddings.py --model llama3

echo ""
echo "========================================================="
echo "END TIME: $(date)"
echo "========================================================="
