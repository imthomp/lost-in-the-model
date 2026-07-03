"""
Cross-lingual anchor analysis: does flattening happen toward English specifically,
or toward any high-resource language?

Motivation (Coulson Rich, Week 9 peer feedback): "Does saudade have a direct
equivalent in German? Could it route through a non-English high-resource language?"

Method:
  For each (word, lang, anchor_lang) triple in data/cross_lingual_anchors.csv:
    1. Compute d(word, anchor_en) — distance to English anchor (from d_en CSV)
    2. Embed anchor_word in anchor_lang using anchor_sentence
    3. Compute d(word, anchor_nonEN) — distance to non-English anchor
    4. Compare: is the word closer to English or to the alternative anchor?

If flattening is specifically English-centric, we expect:
    d(word, anchor_en) < d(word, anchor_nonEN)
    i.e., the word is pulled closer to English than to semantically equivalent
    words in other high-resource languages.

If flattening is just "high-resource convergence," we expect:
    d(word, anchor_nonEN) ≈ d(word, anchor_en)

Outputs:
  results/anchor_lang_{safe}.csv  — per triple: word, lang, anchor_lang, d_en, d_nonEN, ratio
  results/anchor_lang_{safe}.png  — bar chart comparing d_en vs d_nonEN for each word

Usage:
    python src/anchor_lang.py [--model mbert|xlmr|llama3|both|all] [--layer 6]
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR    = "data"
RESULTS_DIR = "results"

MODEL_CONFIGS = {
    "mbert":  {"name": "bert-base-multilingual-cased",  "num_layers": 12, "causal": False},
    "xlmr":   {"name": "xlm-roberta-large",             "num_layers": 24, "causal": False},
    "llama3": {"name": "meta-llama/Meta-Llama-3-8B",    "num_layers": 32, "causal": True},
    "llama31": {"name": "meta-llama/Llama-3.1-8B",      "num_layers": 32, "causal": True},
}

MODEL_SAFE_NAMES = {
    "mbert":  "bert-base-multilingual-cased",
    "xlmr":   "xlm-roberta-large",
    "llama3": "meta-llama/Meta-Llama-3-8B",
    "llama31": "meta-llama/Llama-3.1-8B",
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_cross_lingual_anchors(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_d_en_csv(model_key: str) -> dict:
    """Load d_en CSV → {(word, lang, layer): d_en}."""
    safe = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    path = os.path.join(RESULTS_DIR, f"d_en_{safe}.csv")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found.")
        sys.exit(1)
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[(row["word"], row["lang"], int(row["layer"]))] = float(row["d_en"])
    return out


def load_npz(model_key: str) -> dict:
    """Load embeddings NPZ → {(word, lang): (num_layers, hidden_dim)}."""
    safe = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    path = os.path.join(RESULTS_DIR, f"embeddings_{safe}.npz")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found.")
        sys.exit(1)
    raw = np.load(path)
    return {tuple(k.split("__", 1)): raw[k] for k in raw.files}


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(1.0 - np.dot(a, b))


# ── Non-English anchor embedding ──────────────────────────────────────────────

def embed_anchor_word(model, tokenizer, sentence: str, anchor_word: str,
                      device, num_layers: int) -> np.ndarray:
    """Return (num_layers, hidden_dim) embedding for anchor_word in sentence."""
    import torch
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    hidden_states = outputs.hidden_states
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    word_lower = anchor_word.split()[0].lower()
    indices = [i for i, t in enumerate(tokens)
               if word_lower in t.lower().replace("##", "").replace("▁", "")]
    if not indices:
        indices = list(range(1, len(tokens) - 1))
    return np.stack([
        hidden_states[l + 1][0, indices, :].cpu().numpy().mean(axis=0)
        for l in range(num_layers)
    ])


# ── Main analysis ─────────────────────────────────────────────────────────────

def run_anchor_lang(model_key: str, target_layer: int) -> list[dict]:
    import torch
    from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

    cfg = MODEL_CONFIGS[model_key]
    model_name = cfg["name"]
    num_layers = cfg["num_layers"]
    is_causal  = cfg.get("causal", False)

    anchors_path = os.path.join(DATA_DIR, "cross_lingual_anchors.csv")
    if not os.path.exists(anchors_path):
        print(f"ERROR: {anchors_path} not found.")
        sys.exit(1)

    cross_anchors = load_cross_lingual_anchors(anchors_path)
    d_en_lookup   = load_d_en_csv(model_key)
    embs          = load_npz(model_key)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[{model_key}] Loading {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if is_causal:
        model_obj = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
    else:
        model_obj = AutoModel.from_pretrained(model_name)
    model_obj.eval().to(device)
    print(f"[{model_key}] Model loaded.")

    rows = []
    for entry in cross_anchors:
        word        = entry["word"]
        lang        = entry["lang"]
        anchor_lang = entry["anchor_lang"]
        anchor_word = entry["anchor_word"]
        anchor_sent = entry["anchor_sentence"]

        # Check word embedding exists
        key = (word, lang)
        if key not in embs:
            print(f"  WARNING: embedding not found for ({word}, {lang}), skipping")
            continue

        # d_en from precomputed CSV
        d_en = d_en_lookup.get((word, lang, target_layer))
        if d_en is None:
            print(f"  WARNING: d_en not found for ({word}, {lang}, L{target_layer}), skipping")
            continue

        # Embed non-English anchor
        anchor_emb = embed_anchor_word(
            model_obj, tokenizer, anchor_sent, anchor_word, device, num_layers
        )  # (num_layers, hidden_dim)

        word_vec   = embs[key][target_layer - 1]         # 0-indexed in NPZ
        anchor_vec = anchor_emb[target_layer - 1]

        d_nonEN = cosine_distance(word_vec, anchor_vec)

        ratio = d_en / (d_nonEN + 1e-10)  # < 1 means closer to English

        rows.append({
            "word":        word,
            "lang":        lang,
            "anchor_lang": anchor_lang,
            "anchor_word": anchor_word,
            "layer":       target_layer,
            "d_en":        round(d_en, 6),
            "d_nonEN":     round(d_nonEN, 6),
            "ratio":       round(ratio, 6),
            "en_closer":   1 if d_en < d_nonEN else 0,
        })

        print(f"  {word}({lang}) → EN: {d_en:.3f} | {anchor_word}({anchor_lang}): {d_nonEN:.3f}  "
              f"{'← EN closer' if d_en < d_nonEN else '← non-EN closer'}")

    return rows


def print_summary(rows: list[dict]):
    if not rows:
        return
    print(f"\n{'='*65}")
    print("Summary: is flattening specifically English-centric?")
    print("  en_closer=1 means d_en < d_nonEN (word closer to English)")
    print(f"{'='*65}")

    n_en_closer = sum(r["en_closer"] for r in rows)
    print(f"  {n_en_closer}/{len(rows)} words are closer to their English anchor")
    print(f"  than to the matched non-English high-resource anchor.")
    if n_en_closer / len(rows) > 0.6:
        print("  → Flattening appears specifically English-centric.")
    else:
        print("  → Mixed or non-English-centric flattening.")

    # By word
    from collections import Counter
    word_votes = defaultdict(list)
    for r in rows:
        word_votes[r["word"]].append(r["en_closer"])
    print(f"\n  Per-word vote (fraction of anchor_lang comparisons where EN wins):")
    for word, votes in sorted(word_votes.items(), key=lambda x: -np.mean(x[1])):
        print(f"    {word}: {np.mean(votes):.2f}  ({sum(votes)}/{len(votes)} comparisons)")


def save_csv(model_key: str, rows: list[dict]):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    path = os.path.join(RESULTS_DIR, f"anchor_lang_{safe}.csv")
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["word", "lang", "anchor_lang", "anchor_word",
                           "layer", "d_en", "d_nonEN", "ratio", "en_closer"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def save_plot(model_key: str, rows: list[dict], layer: int):
    if not rows:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    model_name = MODEL_SAFE_NAMES[model_key]

    # Group by word
    from collections import defaultdict
    word_data = defaultdict(list)
    for r in rows:
        word_data[r["word"]].append(r)

    words_sorted = sorted(word_data, key=lambda w: np.mean([r["d_en"] for r in word_data[w]]))
    x = np.arange(len(words_sorted))
    width = 0.35

    d_en_means    = [np.mean([r["d_en"]    for r in word_data[w]]) for w in words_sorted]
    d_nonEN_means = [np.mean([r["d_nonEN"] for r in word_data[w]]) for w in words_sorted]

    fig, ax = plt.subplots(figsize=(max(8, len(words_sorted) * 0.7), 4))
    ax.bar(x - width/2, d_en_means,    width, color="steelblue",   label="d to English anchor")
    ax.bar(x + width/2, d_nonEN_means, width, color="darkorange",  label="d to non-English anchor")
    ax.set_xticks(x)
    ax.set_xticklabels(words_sorted, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(f"Cosine distance at L{layer}")
    ax.set_title(f"English vs. non-English anchor distance — {model_name}")
    ax.legend(fontsize=8)
    ax.axhline(0, color="black", linewidth=0.5)
    fig.tight_layout()

    safe = model_name.replace("/", "_")
    out_path = os.path.join(RESULTS_DIR, f"anchor_lang_{safe}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out_path}")
    plt.close(fig)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Test whether flattening is English-specific or high-resource-general."
    )
    parser.add_argument("--model", choices=["mbert", "xlmr", "llama3", "llama31", "both", "all"],
                        default="both")
    parser.add_argument("--layer", type=int, default=6,
                        help="Layer to analyze (1-indexed, default: 6).")
    args = parser.parse_args()

    models = (["mbert", "xlmr"] if args.model == "both" else
              ["mbert", "xlmr", "llama3"] if args.model == "all" else
              [args.model])

    for model_key in models:
        rows = run_anchor_lang(model_key, args.layer)
        print_summary(rows)
        save_csv(model_key, rows)
        save_plot(model_key, rows, args.layer)

    print("\nAnchor language analysis complete.")


if __name__ == "__main__":
    main()
