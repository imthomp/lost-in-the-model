# Lost in the Model: Cultural Flattening in Multilingual LLMs

This repository accompanies the paper:

> **Lost in Translation, or Lost in the Model? Cultural Flattening in Multilingual LLMs is Phase-Specific and Causally Steerable**
> Isaac M. Thompson. EACL 2027 (submitted).

Culturally untranslatable words — *saudade*, *Schadenfreude*, *janteloven* — lack a precise English equivalent, yet multilingual LLMs represent them geometrically closer to their English glosses than matched translatable controls. This effect follows a **bipartite layer profile** in multilingually-trained decoders: present at input-routing layers (L1–2) and output-preparation layers (L21–31), absent in concept-encoding middle layers (L10–20). The output-preparation effect is causally steerable: pushing representations away from the English anchor flips the model's explanation of a word from English into its own language.

## Dataset: LACUNA

**LACUNA** (Lexical Alignment of Culturally UNtranslatable Abstractions) is a matched-pair benchmark of culturally untranslatable words paired with translatable controls across 23 languages. The core dataset lives in `data/`:

| File | Description |
|---|---|
| `words.csv` | 442 words: untranslatables, controls, and diagnostic tiers |
| `sentences.csv` | 3 native-language context sentences per word |
| `anchor_sentences.csv` | English anchor sentences (one per anchor) |
| `cross_lingual_anchors.csv` | Alternative non-English anchors for the pivot-specificity analysis |

### `words.csv` columns

| Column | Description |
|---|---|
| `word` | The word or phrase |
| `lang` | ISO 639-1 language code |
| `anchor` | English gloss (approximate for untranslatables, exact for controls) |
| `category` | `untranslatable`, `control`, `cultural_noun`, `english_control`, `random_baseline`, or `nonemotional_universal` |
| `mbert_ok` | 1 if the word is included in encoder analyses (0 for languages with poor mBERT tokenization) |

Languages covered: Portuguese, Danish, German, Welsh, Finnish, French, Spanish, Dutch, Norwegian, Italian, Russian, Arabic, Japanese, Korean, Turkish, Greek, Hindi, Icelandic, Czech, Catalan, Indonesian, Swahili, Urdu, Amharic (via cultural nouns), English (anchor controls).

## Reproducing the core result

### Setup

```bash
uv venv && source .venv/bin/activate
uv sync
```

Requires Python 3.10+. On compute nodes, set `HF_HUB_OFFLINE=1`; download models to the HuggingFace cache on a node with internet access first.

### Models

Download the five decoder models before running on compute nodes:

```python
from huggingface_hub import snapshot_download
for repo in [
    "meta-llama/Meta-Llama-3-8B",
    "meta-llama/Meta-Llama-3-70B",
    "CohereForAI/aya-expanse-8b",
    "mistralai/Mistral-7B-v0.1",
    "google/gemma-7b",
]:
    snapshot_download(repo)
```

Encoder models (`bert-base-multilingual-cased`, `xlm-roberta-large`) are fetched automatically by `transformers`.

### Pipeline

```bash
# 1. Extract layer-wise embeddings (GPU required; use SLURM on a cluster)
sbatch scripts/extract_llama3_anchors.sh       # Llama-3-8B
# See scripts/ for other models

# 2. Per-layer statistics with BH-FDR correction
python src/stats.py --model llama3 --n-boot 10000 --n-perm 10000
python src/stats.py --model all

# 3. Per-language matched analysis (confound control)
python src/stats_matched.py --model llama3

# 4. Generate paper figures
python src/plot_profile_comparison.py   # Figure 1: 4-panel model comparison
python src/plot_steering.py             # Figure 2: steering dose-response
python src/plot_saudade.py              # Figure 3: Portuguese qualitative profile

# 5. Regenerate all LaTeX macros from results
python src/build_paper_macros.py
```

The paper itself (`paper/`) is not tracked; macros are generated from `results/` and checked into the repo as `paper/macros.tex`.

### Non-emotional universal control (robustness check)

```bash
# Build the non-emotional control word list (color + kinship terms, 23 languages)
python src/build_nonemotional_controls.py

# Re-embed (GPU required)
sbatch scripts/nonemotional_embed.sh

# Analyze: compare untranslatables vs. non-emotional universals at L26
python src/nonemotional_stats.py
```

## Code structure

```
src/
  extract_embeddings.py       # Layer-wise d_en extraction → results/d_en_{model}.csv
  stats.py                    # Per-layer bootstrap + permutation stats → stats_{model}.csv
  stats_matched.py            # Per-language matched analysis (caliper + mixed model)
  fdr_correction.py           # Benjamini-Hochberg FDR correction
  plot_profile_comparison.py  # Figure 1: 4-panel Δ_L layer profile
  plot_steering.py            # Figure 2: steering dose-response curve
  plot_saudade.py             # Figure 3: Portuguese qualitative case study
  build_paper_macros.py       # SSOT: generates paper/macros.tex from results/
  build_nonemotional_controls.py  # Adds color/kinship control words to dataset
  nonemotional_stats.py       # Non-emotional universality robustness check
  intervention.py             # Activation steering (causal behavioral test)
  lora_intervention.py        # LoRA fine-tuning intervention
  probing.py / probe_heldout.py  # Linear probe experiments
  patch.py                    # Activation patching
  blend_eval.py               # BLEnD cultural-QA evaluation
  sensitivity_matched.py      # Anchor-length sensitivity analysis
  steering_controls.py        # Frequency/training-volume control directions
  masked_prediction_test.py   # MLM anchor-rank behavioral test (encoders)
  review5_analyses.py         # Additional robustness checks
  build_dataset.py            # Original dataset construction script
scripts/
  extract_llama3_anchors.sh   # SLURM: embed Llama-3-8B
  llama31_extract.sh          # SLURM: embed Llama-3.1-8B-Instruct (for steering)
  nonemotional_embed.sh       # SLURM: re-embed for non-emotional control check
  (other model-specific SLURM scripts)
data/
  words.csv                   # Word list (see above)
  sentences.csv               # Context sentences
  anchor_sentences.csv        # English anchor sentences
  cross_lingual_anchors.csv   # Non-English anchor alternatives
  human_annotation/           # Annotation guidelines and pilot annotation sheets
results/
  (generated; not tracked except paper_values.json and summary CSVs)
```

## Citation

If you use the LACUNA dataset, please cite the paper:

```bibtex
@inproceedings{thompson2027lost,
  title     = {Lost in Translation, or Lost in the Model? Cultural Flattening in Multilingual {LLMs} is Phase-Specific and Causally Steerable},
  author    = {Thompson, Isaac M.},
  booktitle = {Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics},
  year      = {2027},
}
```

## License

Code: MIT. Data: CC BY 4.0. See `LICENSE`.
