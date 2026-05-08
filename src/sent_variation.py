"""
Sentence variation stability: how much does d_en vary across the 3 sentences
used per word?

For each (word, lang), we have 3 sentences. Instead of averaging embeddings
before computing d_en, we compute d_en for each sentence independently and
report the within-word standard deviation.

Low variance = results are stable across sentence templates.
High variance for untranslatables relative to controls = the flattening
signal fluctuates with context, suggesting context-dependence of the effect.

Outputs:
  results/sent_variation_{safe}.csv  — per word: mean_d_en, std_d_en by sentence
  results/sent_variation_{safe}.png  — scatter std vs mean, colored by category

Usage:
    python src/sent_variation.py [--model mbert|xlmr|llama3|both|all] [--layer 6]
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
}
MODEL_SAFE_NAMES = {
    "mbert":  "bert-base-multilingual-cased",
    "xlmr":   "xlm-roberta-large",
    "llama3": "meta-llama_Meta-Llama-3-8B",
}


def cosine_distance(a, b):
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(1.0 - np.dot(a, b))


def load_words(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_all_sentences(path):
    """Return {(word, lang): [sent0, sent1, sent2]} (all sent_idx)."""
    out = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for row in sorted(csv.DictReader(f), key=lambda r: int(r["sent_idx"])):
            out[(row["word"], row["lang"])].append(row["sentence"])
    return dict(out)


def load_anchor_sentences(path):
    with open(path, encoding="utf-8") as f:
        return {row["anchor"]: row["sentence"] for row in csv.DictReader(f)}


def embed_word_in_sentence(model, tokenizer, sentence, word, device, num_layers):
    import torch
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    tokens  = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    w_lower = word.split()[0].lower()
    indices = [i for i, t in enumerate(tokens)
               if w_lower in t.lower().replace("##", "").replace("▁", "")]
    if not indices:
        indices = list(range(1, len(tokens) - 1))
    return np.stack([
        outputs.hidden_states[l+1][0, indices, :].cpu().float().numpy().mean(axis=0)
        for l in range(num_layers)
    ])


def run_sent_variation(model_key, target_layer):
    import torch
    from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

    cfg = MODEL_CONFIGS[model_key]
    layer_idx = target_layer - 1

    words        = load_words(os.path.join(DATA_DIR, "words.csv"))
    all_sents    = load_all_sentences(os.path.join(DATA_DIR, "sentences.csv"))
    anchor_sents = load_anchor_sentences(os.path.join(DATA_DIR, "anchor_sentences.csv"))
    target       = [w for w in words if w["category"] in ("untranslatable", "control")]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[{model_key}] Loading {cfg['name']} ...")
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
    print(f"[{model_key}] Model loaded.")

    rows = []
    for i, w in enumerate(target):
        word, lang, anchor, category = w["word"], w["lang"], w["anchor"], w["category"]
        key   = (word, lang)
        sents = all_sents.get(key, [])
        anc_s = anchor_sents.get(anchor)
        if not sents or not anc_s:
            continue

        # Anchor embedding (fixed)
        anc_emb = embed_word_in_sentence(model_obj, tokenizer, anc_s, anchor,
                                          device, cfg["num_layers"])
        anc_vec = anc_emb[layer_idx]

        # Per-sentence d_en
        d_vals = []
        for s in sents:
            try:
                word_emb = embed_word_in_sentence(model_obj, tokenizer, s, word,
                                                   device, cfg["num_layers"])
                d_vals.append(cosine_distance(word_emb[layer_idx], anc_vec))
            except Exception as e:
                print(f"  WARNING: {word}({lang}) sent failed: {e}")

        if len(d_vals) < 2:
            continue

        rows.append({
            "word":        word,
            "lang":        lang,
            "category":    category,
            "layer":       target_layer,
            "n_sentences": len(d_vals),
            "mean_d_en":   round(np.mean(d_vals), 6),
            "std_d_en":    round(np.std(d_vals),  6),
            "cv":          round(np.std(d_vals) / (np.mean(d_vals) + 1e-10), 6),
            "d_per_sent":  ",".join(f"{d:.6f}" for d in d_vals),
        })

        if (i + 1) % 20 == 0 or (i + 1) == len(target):
            print(f"  {i+1}/{len(target)}  {word}({lang}) "
                  f"mean={np.mean(d_vals):.3f} std={np.std(d_vals):.4f}")

    return rows


def print_summary(model_key, rows, layer):
    from scipy import stats as scipy_stats
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    print(f"\n[{model_key}] Sentence variation at L{layer}:")
    for cat in ("untranslatable", "control"):
        cat_rows = by_cat.get(cat, [])
        if not cat_rows:
            continue
        stds = [r["std_d_en"]  for r in cat_rows]
        cvs  = [r["cv"]        for r in cat_rows]
        means= [r["mean_d_en"] for r in cat_rows]
        print(f"  {cat} (n={len(cat_rows)}):")
        print(f"    mean d_en:     {np.mean(means):.4f}")
        print(f"    mean std(d_en):{np.mean(stds):.4f}  "
              f"(CV={np.mean(cvs):.4f})")

    u_stds = [r["std_d_en"] for r in by_cat.get("untranslatable", [])]
    c_stds = [r["std_d_en"] for r in by_cat.get("control", [])]
    if u_stds and c_stds:
        t, p = scipy_stats.ttest_ind(u_stds, c_stds)
        print(f"\n  std(d_en): untr={np.mean(u_stds):.4f}  ctrl={np.mean(c_stds):.4f}")
        print(f"  t-test p={p:.4f}")
        if p >= 0.05:
            print("  → Sentence variation does not differ between groups.")
            print("    Results are equally stable for untranslatables and controls.")
        elif np.mean(u_stds) > np.mean(c_stds):
            print("  → Untranslatables show HIGHER sentence variation.")
            print("    The flattening signal is context-dependent.")
        else:
            print("  → Controls show higher sentence variation.")


def save_csv(model_key, rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe = MODEL_SAFE_NAMES[model_key]
    path = os.path.join(RESULTS_DIR, f"sent_variation_{safe}.csv")
    if not rows:
        return
    fieldnames = ["word", "lang", "category", "layer",
                  "n_sentences", "mean_d_en", "std_d_en", "cv", "d_per_sent"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def save_plot(model_key, rows, layer):
    if not rows:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe   = MODEL_SAFE_NAMES[model_key]
    colors = {"untranslatable": "crimson", "control": "steelblue"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    for cat in ("untranslatable", "control"):
        cat_rows = [r for r in rows if r["category"] == cat]
        means = [r["mean_d_en"] for r in cat_rows]
        stds  = [r["std_d_en"]  for r in cat_rows]
        ax1.scatter(means, stds, alpha=0.6, s=25, color=colors[cat], label=cat)
        # Violin of stds
    ax1.set_xlabel(f"Mean d_en at L{layer}")
    ax1.set_ylabel(f"Std(d_en) across 3 sentences")
    ax1.set_title(f"Sentence variation — {safe}")
    ax1.legend(fontsize=8)

    for cat in ("untranslatable", "control"):
        cat_rows = [r for r in rows if r["category"] == cat]
        cvs  = [r["cv"] for r in cat_rows]
        ax2.hist(cvs, bins=20, alpha=0.6, color=colors[cat],
                 label=f"{cat} (μ={np.mean(cvs):.3f})", density=True)
    ax2.set_xlabel("Coefficient of variation (std/mean)")
    ax2.set_ylabel("Density")
    ax2.set_title(f"CV of d_en — {safe} L{layer}")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, f"sent_variation_{safe}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mbert", "xlmr", "llama3", "both", "all"],
                        default="both")
    parser.add_argument("--layer", type=int, default=6)
    args = parser.parse_args()

    models = (["mbert", "xlmr"] if args.model == "both" else
              ["mbert", "xlmr", "llama3"] if args.model == "all" else
              [args.model])

    for model_key in models:
        rows = run_sent_variation(model_key, args.layer)
        print_summary(model_key, rows, args.layer)
        save_csv(model_key, rows)
        save_plot(model_key, rows, args.layer)

    print("\nSentence variation analysis complete.")


if __name__ == "__main__":
    main()
