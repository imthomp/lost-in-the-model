# Lost in the Model

Do multilingual language models flatten culturally-specific untranslatable words toward English representations? And do they internally route computation through English representations when processing these words?

This project investigates **semantic flattening** and **English routing** in mBERT and XLM-R by extracting contextual embeddings for 50 untranslatable words across 14 languages at every layer, then applying linear probing classifiers and activation patching to characterize both phenomena.

## Research Questions

**RQ1 (Semantic Flattening):** Do untranslatable words cluster toward English anchor embeddings more than matched translatable controls, indicating representational compression toward dominant-language geometry?

**RQ2 (English Routing):** When models process untranslatable words, do they route internal computation through English representations, and at which layers?

## Key Findings

- Flattening is confirmed in both mBERT (Δ = −0.079 at L1, 11/12 languages) and XLM-R (Δ = −0.095 at L1, 12/14 languages), and is strongest at early layers.
- The effect is paradoxical: controls are exact translations but sit *farther* from English than untranslatables with only approximate anchors.
- Language-of-origin probing is inverted: untranslatables retain *more* language-specific geometry than controls.
- mBERT routes through English from L1; XLM-R routes only in its final 6 layers (L19–L24).

## Setup

```bash
uv venv && source .venv/bin/activate
uv sync
```

Requires Python 3.10+. Models (`bert-base-multilingual-cased`, `xlm-roberta-large`) are loaded from the local HuggingFace cache (`HF_HUB_OFFLINE=1` on compute nodes).

## Project Structure

```
src/
  build_dataset.py        # Construct data/words.csv, sentences.csv, anchor_sentences.csv
  extract_embeddings.py   # Layer-wise d_en extraction → results/d_en_{model}.csv
  analyze.py              # 4-condition gradient, per-language Δ → results/analysis_{model}.png
  probing.py              # Category + language-of-origin probes → results/probing_{model}.png
  cross_lingual.py        # Cross-lingual family analysis → results/cross_lingual_{model}.png
  patch.py                # Activation patching (RQ2) → results/patch_{model}.png
  compare.py              # Cross-model comparison figures → results/compare_*.png
  feasibility.py          # Early pilot experiments
data/
  words.csv               # 124 words (untranslatables, controls, boundary conditions)
  sentences.csv           # 3 usage sentences per word
  anchor_sentences.csv    # English anchor sentences
results/
  d_en_{model}.csv        # Layer-wise d_en per word
  patch_effects_{model}.csv  # Patch effect per word/layer
  *.png                   # All analysis figures
scripts/
  extract_embeddings.sh   # SLURM job for embedding extraction
  patch.sh                # SLURM job for activation patching
```

## Reproducing Results

```bash
# 1. Extract embeddings (SLURM recommended for full run)
sbatch scripts/extract_embeddings.sh

# 2. Run analysis, probing, cross-lingual, patching
python src/analyze.py --model both
python src/probing.py --model both
python src/cross_lingual.py --model both
sbatch scripts/patch.sh

# 3. Cross-model comparison figures
python src/compare.py
```

All scripts support `--dry-run` for validation on login nodes.
