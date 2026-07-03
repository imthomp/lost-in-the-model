"""
Anchor sensitivity analysis: are results stable across anchor choices?

For each untranslatable word that has alternative English anchors defined in
data/anchor_alternatives.csv, re-embed using each alternative anchor and
compute d_en. If Δ_L (mean_d_en_untranslatable − mean_d_en_control) is
consistent in sign and magnitude across anchor choices, anchor selection is
not driving the finding.

Method:
  1. Load existing embeddings NPZ (already extracted).
  2. For each (word, lang, anchor_alt), embed the anchor_alt word in its
     anchor_alt_sentence using the same model.
  3. Compute d_en_alt = cosine_distance(word_emb[layer], anchor_alt_emb[layer]).
  4. Compare Δ_L across original anchor vs. each alternative.

Outputs:
  results/anchor_sensitivity_{safe}.csv  — per-word d_en under each anchor
  results/anchor_sensitivity_{safe}.png  — scatter: original d_en vs. alt d_en

Usage:
    python src/anchor_sensitivity.py [--model mbert|xlmr|both] [--layer 6]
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
    "llama3": "meta-llama_Meta-Llama-3-8B",
    "llama31": "meta-llama_Llama-3.1-8B",
}


def cosine_distance(a, b):
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(1.0 - np.dot(a, b))


def load_npz(model_key):
    safe = MODEL_SAFE_NAMES[model_key]
    path = os.path.join(RESULTS_DIR, f"embeddings_{safe}.npz")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found.")
        sys.exit(1)
    raw = np.load(path)
    return {tuple(k.split("__", 1)): raw[k] for k in raw.files}


def load_words(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_anchor_alternatives(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def load_original_anchors(path):
    """Return {anchor_word: sentence}."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["anchor"]] = row["sentence"]
    return out


def embed_anchor(model, tokenizer, sentence, anchor_word, device, num_layers, is_causal):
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
        hidden_states[l + 1][0, indices, :].cpu().float().numpy().mean(axis=0)
        for l in range(num_layers)
    ])  # (num_layers, hidden_dim)


def run_anchor_sensitivity(model_key, target_layer):
    import torch
    from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

    cfg = MODEL_CONFIGS[model_key]
    safe = MODEL_SAFE_NAMES[model_key]

    embs          = load_npz(model_key)
    words         = load_words(os.path.join(DATA_DIR, "words.csv"))
    alt_anchors   = load_anchor_alternatives(os.path.join(DATA_DIR, "anchor_alternatives.csv"))
    orig_anchors  = load_original_anchors(os.path.join(DATA_DIR, "anchor_sentences.csv"))

    # word_meta: {(word,lang): {anchor, category}}
    word_meta = {(r["word"], r["lang"]): r for r in words}

    # Group alternatives by (word, lang)
    alts_by_word = defaultdict(list)
    for row in alt_anchors:
        alts_by_word[(row["word"], row["lang"])].append(row)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[{model_key}] Loading model ...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if cfg["causal"]:
        model_obj = AutoModelForCausalLM.from_pretrained(
            cfg["name"],
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
    else:
        model_obj = AutoModel.from_pretrained(cfg["name"])
    model_obj.eval().to(device)

    rows_out = []
    layer_idx = target_layer - 1  # 0-indexed

    for (word, lang), alts in sorted(alts_by_word.items()):
        meta = word_meta.get((word, lang))
        if meta is None or meta["category"] != "untranslatable":
            continue
        if (word, lang) not in embs:
            print(f"  WARNING: no embedding for ({word}, {lang}), skipping")
            continue

        word_vec = embs[(word, lang)][layer_idx]
        orig_anchor = meta["anchor"]
        orig_sent   = orig_anchors.get(orig_anchor)
        if orig_sent is None:
            continue

        # Original d_en
        orig_emb = embed_anchor(model_obj, tokenizer, orig_sent, orig_anchor,
                                 device, cfg["num_layers"], cfg["causal"])
        d_orig = cosine_distance(word_vec, orig_emb[layer_idx])

        rows_out.append({
            "word": word, "lang": lang, "anchor": orig_anchor,
            "anchor_type": "original", "layer": target_layer,
            "d_en": round(d_orig, 6),
        })

        # Alternatives
        for alt in alts:
            alt_emb = embed_anchor(model_obj, tokenizer, alt["anchor_alt_sentence"],
                                    alt["anchor_alt"], device, cfg["num_layers"], cfg["causal"])
            d_alt = cosine_distance(word_vec, alt_emb[layer_idx])
            rows_out.append({
                "word": word, "lang": lang, "anchor": alt["anchor_alt"],
                "anchor_type": "alternative", "layer": target_layer,
                "d_en": round(d_alt, 6),
            })
            print(f"  {word}({lang})  orig={d_orig:.3f}  alt={alt['anchor_alt']}:{d_alt:.3f}")

    return rows_out


def save_csv(model_key, rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe = MODEL_SAFE_NAMES[model_key]
    path = os.path.join(RESULTS_DIR, f"anchor_sensitivity_{safe}.csv")
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["word", "lang", "anchor", "anchor_type", "layer", "d_en"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def save_plot(model_key, rows, layer):
    if not rows:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe = MODEL_SAFE_NAMES[model_key]

    # Per word: original d_en vs. mean(alt d_en)
    by_word = defaultdict(lambda: {"orig": None, "alts": []})
    for r in rows:
        key = (r["word"], r["lang"])
        if r["anchor_type"] == "original":
            by_word[key]["orig"] = r["d_en"]
        else:
            by_word[key]["alts"].append(r["d_en"])

    orig_vals, alt_means, alt_stds = [], [], []
    labels = []
    for key, d in by_word.items():
        if d["orig"] is not None and d["alts"]:
            orig_vals.append(d["orig"])
            alt_means.append(np.mean(d["alts"]))
            alt_stds.append(np.std(d["alts"]))
            labels.append(f"{key[0]}({key[1]})")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.errorbar(orig_vals, alt_means, yerr=alt_stds, fmt="o", alpha=0.7,
                color="steelblue", capsize=3, markersize=5)
    lims = [min(orig_vals + alt_means) - 0.01, max(orig_vals + alt_means) + 0.01]
    ax.plot(lims, lims, "k--", linewidth=0.8, label="y=x")
    ax.set_xlabel(f"d_en with original anchor (L{layer})")
    ax.set_ylabel(f"d_en with alternative anchors (mean ± std)")
    ax.set_title(f"Anchor sensitivity — {safe}\n(Pearson r shown in legend)")
    r = np.corrcoef(orig_vals, alt_means)[0, 1]
    ax.legend([f"y=x", f"r={r:.3f}"], fontsize=9)
    fig.tight_layout()

    out = os.path.join(RESULTS_DIR, f"anchor_sensitivity_{safe}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)


def print_summary(model_key, rows, layer):
    by_word = defaultdict(lambda: {"orig": None, "alts": []})
    for r in rows:
        key = (r["word"], r["lang"])
        if r["anchor_type"] == "original":
            by_word[key]["orig"] = r["d_en"]
        else:
            by_word[key]["alts"].append(r["d_en"])

    orig_vals, alt_means = [], []
    for d in by_word.values():
        if d["orig"] is not None and d["alts"]:
            orig_vals.append(d["orig"])
            alt_means.append(np.mean(d["alts"]))

    if not orig_vals:
        return
    r = np.corrcoef(orig_vals, alt_means)[0, 1]
    same_dir = sum(1 for o, a in zip(orig_vals, alt_means)
                   if (o > np.mean(orig_vals)) == (a > np.mean(alt_means)))
    print(f"\n[{model_key}] Anchor sensitivity at L{layer}:")
    print(f"  Pearson r (orig vs alt d_en): {r:.3f}")
    print(f"  Same relative rank:           {same_dir}/{len(orig_vals)}")
    if r > 0.85:
        print("  → Results are highly stable across anchor choices.")
    elif r > 0.6:
        print("  → Results are moderately stable across anchor choices.")
    else:
        print("  → Notable sensitivity to anchor choice — investigate further.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mbert", "xlmr", "llama3", "llama31", "both", "all"],
                        default="both")
    parser.add_argument("--layer", type=int, default=6)
    args = parser.parse_args()

    models = (["mbert", "xlmr"] if args.model == "both" else
              ["mbert", "xlmr", "llama3"] if args.model == "all" else
              [args.model])

    for model_key in models:
        rows = run_anchor_sensitivity(model_key, args.layer)
        print_summary(model_key, rows, args.layer)
        save_csv(model_key, rows)
        save_plot(model_key, rows, args.layer)

    print("\nAnchor sensitivity analysis complete.")


if __name__ == "__main__":
    main()
