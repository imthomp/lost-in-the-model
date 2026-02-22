# Lost in the Model

Do multilingual LLMs flatten culturally-specific untranslatable words toward English representations? And when processing low-resource languages, do they internally borrow representations from high-resource language neighbors?

This project investigates **semantic flattening** in mBERT and XLM-R by extracting contextual embeddings for ~80 culturally-specific words (e.g., `saudade`, `hygge`, `hiraeth`) across 10+ languages at every layer, then running linear probes and activation patching to quantify how much each word's representation collapses toward its English near-equivalent.

## Research Questions

1. **RQ1 (Flattening):** Does the cosine distance between a word's embedding and its English anchor decrease in higher layers, and does this vary by language resource level?
2. **RQ2 (Borrowing):** Does activation patching from a high-resource language reduce the model's uncertainty when processing the same concept in a low-resource language?

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt  # or: uv sync
```

## Project Structure

```
src/
  feasibility.py         # Initial feasibility experiments
data/
  words.csv              # Master word list with language/resource metadata
  sentences.csv          # 5 source sentences per word
results/
  figures/               # CSP heatmaps, layer plots, patching heatmaps
```
