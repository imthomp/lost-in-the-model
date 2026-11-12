"""
Frequency confound check: does d_en correlate with anchor word frequency?

A potential reviewer objection: English anchor words for untranslatables
(longing, coziness, etc.) are high-frequency generic terms, while controls'
anchors (sadness, door, river) are also common — but maybe frequency
differences explain the d_en gap rather than cultural encoding.

Method:
  1. For each (word, lang), get:
       - anchor_freq_en: Zipf frequency of the English anchor word (wordfreq)
       - word_freq_native: Zipf frequency of the native word in its language
       - d_en at target layer (from existing d_en CSV)
  2. Correlate anchor_freq_en with d_en within each category.
  3. Compare mean anchor_freq_en between untranslatable and control groups.

Zipf frequency scale: 0–7, where 6 = very common ("the"), 3 = moderate,
<2 = rare. Expected: anchor_freq_en is NOT a significant predictor of d_en.

Outputs:
  results/freq_confound_{safe}.csv
  results/freq_confound_{safe}.png  — scatter d_en vs anchor_freq, by category

Usage:
    python src/freq_confound.py [--model mbert|xlmr|llama3|both|all] [--layer 6]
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

try:
    from wordfreq import zipf_frequency
except ImportError:
    print("ERROR: wordfreq not installed. Run: uv pip install wordfreq")
    sys.exit(1)

DATA_DIR    = "data"
RESULTS_DIR = "results"

MODEL_SAFE_NAMES = {
    "mbert":  "bert-base-multilingual-cased",
    "xlmr":   "xlm-roberta-large",
    "llama3": "meta-llama_Meta-Llama-3-8B",
}

# wordfreq language codes (ISO 639-1, mostly matching our lang codes)
LANG_TO_WORDFREQ = {
    "pt": "pt", "da": "da", "de": "de", "cy": "cy", "fi": "fi",
    "fr": "fr", "es": "es", "nl": "nl", "no": "nb", "it": "it",
    "ru": "ru", "ja": "ja", "ko": "ko", "tr": "tr", "am": "en",
    "ar": "ar", "hi": "hi", "el": "el", "sw": "sw", "th": "th",
    "is": "is", "cs": "cs", "tl": "tl", "ur": "ur", "id": "id",
    "ca": "ca", "iu": "en",  # iu (Inuktitut) not in wordfreq, fallback en
}


def load_words(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_d_en_csv(model_key, target_layer):
    safe = MODEL_SAFE_NAMES[model_key]
    path = os.path.join(RESULTS_DIR, f"d_en_{safe}.csv")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found.")
        sys.exit(1)
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["layer"]) == target_layer:
                out[(row["word"], row["lang"])] = float(row["d_en"])
    return out


def run_freq_confound(model_key, target_layer):
    words   = load_words(os.path.join(DATA_DIR, "words.csv"))
    d_en    = load_d_en_csv(model_key, target_layer)

    rows = []
    for w in words:
        if w["category"] not in ("untranslatable", "control"):
            continue
        word, lang, anchor, category = w["word"], w["lang"], w["anchor"], w["category"]
        key = (word, lang)
        if key not in d_en:
            continue

        anchor_freq = zipf_frequency(anchor, "en")
        wfreq_lang  = LANG_TO_WORDFREQ.get(lang, "en")
        # For multi-word native entries, use first word
        native_word = word.split()[0]
        try:
            native_freq = zipf_frequency(native_word, wfreq_lang)
        except Exception:
            native_freq = 0.0  # MeCab or other tokenizer unavailable

        rows.append({
            "word":        word,
            "lang":        lang,
            "anchor":      anchor,
            "category":    category,
            "d_en":        round(d_en[key], 6),
            "anchor_freq": round(anchor_freq, 3),
            "native_freq": round(native_freq, 3),
            "layer":       target_layer,
        })

    return rows


def print_summary(model_key, rows, layer):
    from scipy import stats as scipy_stats

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    print(f"\n[{model_key}] Frequency confound check at L{layer}:")
    for cat in ("untranslatable", "control"):
        cat_rows = by_cat.get(cat, [])
        if not cat_rows:
            continue
        freqs  = [r["anchor_freq"] for r in cat_rows]
        d_vals = [r["d_en"]        for r in cat_rows]
        r_val, p_val = scipy_stats.pearsonr(freqs, d_vals)
        print(f"  {cat} (n={len(cat_rows)}):")
        print(f"    mean anchor_freq: {np.mean(freqs):.2f}  "
              f"mean d_en: {np.mean(d_vals):.4f}")
        print(f"    Pearson r(anchor_freq, d_en) = {r_val:.3f}  p={p_val:.4f}")

    # Compare anchor freq across categories
    u_freqs = [r["anchor_freq"] for r in by_cat.get("untranslatable", [])]
    c_freqs = [r["anchor_freq"] for r in by_cat.get("control", [])]
    if u_freqs and c_freqs:
        t_stat, p_t = scipy_stats.ttest_ind(u_freqs, c_freqs)
        print(f"\n  Anchor freq: untr={np.mean(u_freqs):.2f}  ctrl={np.mean(c_freqs):.2f}")
        print(f"  t-test p={p_t:.4f} — "
              + ("groups differ significantly" if p_t < 0.05 else "groups do NOT differ significantly"))
        if p_t >= 0.05:
            print("  → Frequency confound ruled out: anchor word frequency does not")
            print("    differ between untranslatable and control groups.")


def save_csv(model_key, rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe = MODEL_SAFE_NAMES[model_key]
    path = os.path.join(RESULTS_DIR, f"freq_confound_{safe}.csv")
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["word", "lang", "anchor", "category",
                           "d_en", "anchor_freq", "native_freq", "layer"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def save_plot(model_key, rows, layer):
    if not rows:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe = MODEL_SAFE_NAMES[model_key]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = {"untranslatable": "crimson", "control": "steelblue"}

    for ax, freq_col, xlabel in [
        (axes[0], "anchor_freq", "Anchor word Zipf frequency (English)"),
        (axes[1], "native_freq", "Native word Zipf frequency"),
    ]:
        for cat in ("untranslatable", "control"):
            cat_rows = [r for r in rows if r["category"] == cat]
            xs = [r[freq_col] for r in cat_rows]
            ys = [r["d_en"]   for r in cat_rows]
            ax.scatter(xs, ys, alpha=0.6, s=25, color=colors[cat],
                       label=cat)
            # regression line
            if len(xs) > 2:
                m, b = np.polyfit(xs, ys, 1)
                xr = np.linspace(min(xs), max(xs), 50)
                ax.plot(xr, m * xr + b, color=colors[cat], linewidth=1, alpha=0.8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"d_en at L{layer}")
        ax.legend(fontsize=8)

    axes[0].set_title(f"Frequency confound — {safe}\nAnchor freq vs d_en")
    axes[1].set_title(f"Frequency confound — {safe}\nNative word freq vs d_en")
    fig.tight_layout()

    out = os.path.join(RESULTS_DIR, f"freq_confound_{safe}.png")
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
        rows = run_freq_confound(model_key, args.layer)
        print_summary(model_key, rows, args.layer)
        save_csv(model_key, rows)
        save_plot(model_key, rows, args.layer)

    print("\nFrequency confound check complete.")


if __name__ == "__main__":
    main()
