"""
Training data correlation: does per-language flattening severity correlate
with that language's share in the model's pre-training corpus?

If the English-centric interlingua is caused by training data imbalance,
languages with less pre-training data should show stronger flattening
(more negative Δ_L) because the model has fewer native-language examples
to build distinct representations.

Training data sources:
  mBERT: Wikipedia, exponentially smoothed (α=0.7). Sizes from the mBERT
         release and Wikipedia dump statistics (Devlin et al. 2019,
         Wu & Dredze 2020 https://aclanthology.org/2020.acl-main.536/).
  XLM-R: CC-100 corpus (Conneau et al. 2020, Table 1,
         https://aclanthology.org/2020.acl-main.747/).

Sizes are in GB of deduplicated text (XLM-R) or approximate Wikipedia
article counts (mBERT), hardcoded for HF_HUB_OFFLINE compatibility.

Outputs:
  results/training_data_corr.csv   — per-lang: delta, train_size, model
  results/training_data_corr.png   — scatter plot, both models

Usage:
    python src/training_data_corr.py [--layer 6]
"""

import argparse
import csv
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR    = "data"
RESULTS_DIR = "results"

MODEL_SAFE_NAMES = {
    "mbert": "bert-base-multilingual-cased",
    "xlmr":  "xlm-roberta-large",
}

# XLM-R CC-100 corpus sizes in GB (Conneau et al. 2020, Table 1)
# Only languages in our dataset
XLMR_TRAIN_GB = {
    "en": 301.0, "de": 66.6,  "fr": 55.7,  "ru": 50.0,  "es": 45.7,
    "it": 26.8,  "pt": 23.2,  "nl": 18.4,  "ja": 26.1,  "ar": 17.7,
    "cs": 11.3,  "id": 10.6,  "tr":  8.2,  "ko":  7.8,  "fi":  4.3,
    "el":  8.5,  "da":  5.2,  "no":  4.4,  "hi":  5.8,  "ca":  2.0,
    "ur":  0.9,  "sw":  0.5,  "tl":  0.8,  "th": 10.3,  "is":  0.5,
    "cy":  0.3,  "iu":  0.01,
}

# mBERT Wikipedia article counts (millions), approximate from Wikipedia stats
# (Nov 2018 dump, as used by mBERT).  Source: Wikipedia article count pages.
# After exponential smoothing these don't map perfectly to proportions,
# but raw article counts are the best available proxy.
MBERT_WIKI_ARTICLES_M = {
    "en": 5.74,  "de": 2.35,  "fr": 2.08,  "ru": 1.56,  "it": 1.54,
    "es": 1.50,  "pt": 0.98,  "nl": 1.97,  "ja": 1.12,  "ar": 0.57,
    "cs": 0.42,  "id": 0.49,  "tr": 0.32,  "ko": 0.46,  "fi": 0.48,
    "el": 0.18,  "da": 0.26,  "no": 0.49,  "hi": 0.14,  "ca": 0.63,
    "ur": 0.16,  "sw": 0.05,  "tl": 0.10,  "th": 0.13,  "is": 0.05,
    "cy": 0.09,  "iu": 0.001,
}

# Language family colors for plotting
LANG_FAMILY_COLORS = {
    "cy": "purple",  "is": "purple",
    "fi": "teal",
    "ru": "red",     "cs": "red",
    "ar": "orange",  "ur": "orange",
    "hi": "brown",
    "sw": "olive",
    "tl": "pink",
    "ja": "gray",    "ko": "gray",    "th": "gray",
    "tr": "saddlebrown",
    "iu": "black",
}
DEFAULT_COLOR = "steelblue"


def load_lang_delta(safe, layer):
    path = os.path.join(RESULTS_DIR, f"d_en_{safe}.csv")
    words_meta = {(r["word"], r["lang"]): r["category"]
                  for r in csv.DictReader(open(os.path.join(DATA_DIR, "words.csv")))}
    by_lang_cat = defaultdict(lambda: defaultdict(list))
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) != layer:
                continue
            cat = words_meta.get((r["word"], r["lang"]))
            if cat in ("untranslatable", "control"):
                by_lang_cat[r["lang"]][cat].append(float(r["d_en"]))
    deltas = {}
    for lang, cats in by_lang_cat.items():
        u = cats.get("untranslatable", [])
        c = cats.get("control", [])
        if len(u) >= 2 and len(c) >= 2:
            deltas[lang] = (np.mean(u) - np.mean(c),
                            len(u), len(c))
    return deltas


def run_correlation(layer):
    from scipy import stats as scipy_stats

    rows = []
    for model_key, safe in MODEL_SAFE_NAMES.items():
        train_sizes = XLMR_TRAIN_GB if model_key == "xlmr" else MBERT_WIKI_ARTICLES_M
        size_label  = "CC-100 (GB)" if model_key == "xlmr" else "Wikipedia articles (M)"
        deltas = load_lang_delta(safe, layer)

        for lang, (delta, n_u, n_c) in deltas.items():
            size = train_sizes.get(lang)
            if size is None:
                continue
            rows.append({
                "model":      model_key,
                "lang":       lang,
                "delta":      round(delta, 6),
                "train_size": size,
                "size_label": size_label,
                "n_untr":     n_u,
                "n_ctrl":     n_c,
                "layer":      layer,
            })

    # Print correlations
    print(f"\nTraining data correlation at L{layer}:")
    for model_key in ("mbert", "xlmr"):
        model_rows = [r for r in rows if r["model"] == model_key]
        xs = [r["train_size"] for r in model_rows]
        ys = [r["delta"]      for r in model_rows]
        r_val, p_val = scipy_stats.pearsonr(xs, ys)
        r_sp, p_sp   = scipy_stats.spearmanr(xs, ys)
        print(f"  {model_key}: n={len(model_rows)}  "
              f"Pearson r={r_val:.3f} (p={p_val:.3f})  "
              f"Spearman ρ={r_sp:.3f} (p={p_sp:.3f})")
        if p_val < 0.05 or p_sp < 0.05:
            print(f"  → Significant correlation: larger training data → less flattening")
        else:
            print(f"  → No significant correlation at p<0.05")
        # Show extremes
        by_delta = sorted(model_rows, key=lambda r: r["delta"])
        print(f"    Most flattened: {by_delta[0]['lang']} Δ={by_delta[0]['delta']:.3f} "
              f"(size={by_delta[0]['train_size']})")
        print(f"    Least flattened: {by_delta[-1]['lang']} Δ={by_delta[-1]['delta']:.3f} "
              f"(size={by_delta[-1]['train_size']})")

    return rows


def save_csv(rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "training_data_corr.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model", "lang", "delta", "train_size",
                           "size_label", "n_untr", "n_ctrl", "layer"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {path}")


def save_plot(rows, layer):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, model_key, title_suffix in [
        (axes[0], "mbert", "mBERT — Wikipedia articles"),
        (axes[1], "xlmr",  "XLM-R — CC-100 (GB)"),
    ]:
        model_rows = [r for r in rows if r["model"] == model_key]
        xs = np.array([r["train_size"] for r in model_rows])
        ys = np.array([r["delta"]      for r in model_rows])
        langs = [r["lang"] for r in model_rows]
        colors = [LANG_FAMILY_COLORS.get(l, DEFAULT_COLOR) for l in langs]

        ax.scatter(xs, ys, c=colors, alpha=0.8, s=60, zorder=3)
        for x, y, l in zip(xs, ys, langs):
            ax.annotate(l, (x, y), textcoords="offset points",
                        xytext=(4, 3), fontsize=7)

        # Regression line
        if len(xs) > 2:
            m, b = np.polyfit(np.log1p(xs), ys, 1)
            xr = np.linspace(min(xs), max(xs), 100)
            ax.plot(xr, m * np.log1p(xr) + b, "k--", linewidth=1, alpha=0.6)

        ax.axhline(0, color="gray", linewidth=0.6, linestyle=":")
        ax.set_xlabel(f"Training data size ({title_suffix.split('—')[1].strip()})")
        ax.set_ylabel(f"Δ_L at L{layer} (untr − ctrl mean d_en)")
        ax.set_title(f"Training data vs. flattening — {title_suffix.split('—')[0].strip()}")
        ax.set_xscale("log")

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "training_data_corr.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=6)
    args = parser.parse_args()

    rows = run_correlation(args.layer)
    save_csv(rows)
    save_plot(rows, args.layer)
    print("\nTraining data correlation complete.")


if __name__ == "__main__":
    main()
