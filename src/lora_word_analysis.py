"""
Per-word LoRA intervention analysis.

Compares d_en before and after LoRA fine-tuning for each individual word,
identifying which words were most/least affected and whether word-level
characteristics (language family, typological distance, word length, anchor
frequency) predict LoRA responsiveness.

Uses:
  results/d_en_meta-llama_Meta-Llama-3-8B.csv  — baseline
  results/lora_d_en.csv                         — post-LoRA
  results/freq_confound_meta-llama_Meta-Llama-3-8B.csv — anchor frequency

Outputs:
  results/lora_word_analysis.csv
  results/lora_word_analysis.png   — ranked bar chart + scatter vs frequency

Usage:
    python src/lora_word_analysis.py [--layer 6]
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

LLAMA_SAFE  = "meta-llama_Meta-Llama-3-8B"

LANG_TO_FAMILY = {
    "pt": "Romance", "fr": "Romance", "es": "Romance", "it": "Romance",
    "ca": "Romance", "ro": "Romance",
    "de": "Germanic", "nl": "Germanic", "da": "Germanic", "no": "Germanic",
    "sv": "Germanic", "is": "Germanic", "af": "Germanic",
    "cy": "Celtic",   "ga": "Celtic",
    "ru": "Slavic",   "cs": "Slavic",   "pl": "Slavic",
    "fi": "Uralic",
    "tr": "Turkic",
    "ja": "Japonic",  "ko": "Koreanic",
    "ar": "Semitic",  "am": "Semitic",
    "hi": "Indo-Aryan", "ur": "Indo-Aryan",
    "sw": "Bantu",
    "tl": "Austronesian",
    "th": "Tai-Kadai",
    "el": "Hellenic",
    "id": "Austronesian",
    "iu": "Eskimo-Aleut",
}

FAMILY_COLORS = {
    "Romance": "steelblue",   "Germanic": "forestgreen",
    "Celtic": "purple",       "Slavic": "red",
    "Uralic": "teal",         "Turkic": "saddlebrown",
    "Japonic": "gray",        "Koreanic": "darkgray",
    "Semitic": "orange",      "Indo-Aryan": "brown",
    "Bantu": "olive",         "Austronesian": "pink",
    "Tai-Kadai": "gold",      "Hellenic": "coral",
    "Eskimo-Aleut": "black",  "Other": "silver",
}


def load_d_en(path, layer):
    """Return {(word, lang): d_en} at given layer."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) == layer:
                out[(r["word"], r["lang"])] = float(r["d_en"])
    return out


def load_words():
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_freq(path):
    """Return {(word, lang): anchor_freq} from freq_confound CSV."""
    out = {}
    try:
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out[(r["word"], r["lang"])] = float(r["anchor_freq"])
    except FileNotFoundError:
        pass
    return out


def run_lora_word_analysis(layer):
    from scipy import stats as scipy_stats

    baseline_path = os.path.join(RESULTS_DIR, f"d_en_{LLAMA_SAFE}.csv")
    lora_path     = os.path.join(RESULTS_DIR, "lora_d_en.csv")
    freq_path     = os.path.join(RESULTS_DIR, f"freq_confound_{LLAMA_SAFE}.csv")

    baseline = load_d_en(baseline_path, layer)
    lora     = load_d_en(lora_path, layer)
    words    = load_words()
    freq     = load_freq(freq_path)

    word_meta = {(r["word"], r["lang"]): r for r in words}
    rows = []

    for key, d_base in baseline.items():
        d_lora = lora.get(key)
        if d_lora is None:
            continue
        meta     = word_meta.get(key, {})
        category = meta.get("category", "")
        if category not in ("untranslatable", "control"):
            continue

        word, lang = key
        change = d_lora - d_base   # positive = more distance (less flattening)
        pct    = change / (abs(d_base) + 1e-10) * 100

        rows.append({
            "word":       word,
            "lang":       lang,
            "category":   category,
            "family":     LANG_TO_FAMILY.get(lang, "Other"),
            "d_base":     round(d_base, 6),
            "d_lora":     round(d_lora, 6),
            "change":     round(change, 6),
            "pct_change": round(pct, 2),
            "anchor_freq": freq.get(key, np.nan),
        })

    # Summary
    untr = [r for r in rows if r["category"] == "untranslatable"]
    ctrl = [r for r in rows if r["category"] == "control"]
    print(f"\nLoRA per-word analysis at L{layer}:")
    for label, grp in [("untranslatable", untr), ("control", ctrl)]:
        if not grp:
            continue
        changes = [r["change"] for r in grp]
        reduced = sum(1 for c in changes if c > 0)
        print(f"  {label} (n={len(grp)}): mean change={np.mean(changes):+.4f} "
              f"({reduced}/{len(grp)} reduced flattening)")

    # Which untranslatables changed most/least?
    if untr:
        untr_sorted = sorted(untr, key=lambda r: r["change"], reverse=True)
        print(f"\n  Top 5 most reduced (untranslatable):")
        for r in untr_sorted[:5]:
            print(f"    {r['word']}({r['lang']}) "
                  f"d_base={r['d_base']:.3f} → d_lora={r['d_lora']:.3f} "
                  f"change={r['change']:+.4f}")
        print(f"\n  Top 5 least reduced / worsened:")
        for r in untr_sorted[-5:]:
            print(f"    {r['word']}({r['lang']}) "
                  f"d_base={r['d_base']:.3f} → d_lora={r['d_lora']:.3f} "
                  f"change={r['change']:+.4f}")

    # Correlation: does anchor frequency predict LoRA responsiveness?
    freq_vals = [r["anchor_freq"] for r in untr if not np.isnan(r["anchor_freq"])]
    chg_vals  = [r["change"]      for r in untr if not np.isnan(r["anchor_freq"])]
    if len(freq_vals) > 5:
        r_val, p_val = scipy_stats.pearsonr(freq_vals, chg_vals)
        print(f"\n  Correlation (anchor_freq, LoRA change): r={r_val:.3f} p={p_val:.3f}")

    # Family-level summary
    by_family = defaultdict(list)
    for r in untr:
        by_family[r["family"]].append(r["change"])
    print(f"\n  Mean change by language family (untranslatable):")
    for fam, vals in sorted(by_family.items(), key=lambda x: np.mean(x[1]), reverse=True):
        print(f"    {fam}: {np.mean(vals):+.4f} (n={len(vals)})")

    return rows


def save_csv(rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "lora_word_analysis.csv")
    fieldnames = ["word", "lang", "category", "family",
                  "d_base", "d_lora", "change", "pct_change", "anchor_freq"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {path}")


def save_plot(rows, layer):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    untr = sorted([r for r in rows if r["category"] == "untranslatable"],
                  key=lambda r: r["change"], reverse=True)
    ctrl = [r for r in rows if r["category"] == "control"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Ranked bar chart of per-word LoRA change (untranslatable)
    labels = [f"{r['word']}({r['lang']})" for r in untr]
    vals   = [r["change"] for r in untr]
    colors = [FAMILY_COLORS.get(r["family"], "silver") for r in untr]
    y_pos  = range(len(labels))
    ax1.barh(list(y_pos), vals, color=colors, alpha=0.8)
    ax1.set_yticks(list(y_pos))
    ax1.set_yticklabels(labels, fontsize=6)
    ax1.axvline(0, color="black", linewidth=0.8)
    ax1.set_xlabel("Δ d_en after LoRA (positive = less flattening)")
    ax1.set_title(f"Per-word LoRA effect — Llama-3 L{layer}\n(colored by language family)")
    ax1.invert_yaxis()

    # Scatter: anchor frequency vs. LoRA change
    freq_u = [r["anchor_freq"] for r in untr if not np.isnan(r["anchor_freq"])]
    chg_u  = [r["change"]      for r in untr if not np.isnan(r["anchor_freq"])]
    freq_c = [r["anchor_freq"] for r in ctrl  if not np.isnan(r["anchor_freq"])]
    chg_c  = [r["change"]      for r in ctrl  if not np.isnan(r["anchor_freq"])]

    ax2.scatter(freq_u, chg_u, color="crimson",    alpha=0.6, s=30, label="untranslatable")
    ax2.scatter(freq_c, chg_c, color="steelblue",  alpha=0.6, s=30, label="control")
    if len(freq_u) > 2:
        m, b = np.polyfit(freq_u, chg_u, 1)
        xr = np.linspace(min(freq_u), max(freq_u), 50)
        ax2.plot(xr, m*xr+b, "crimson", linewidth=1, alpha=0.7)
    ax2.axhline(0, color="gray", linewidth=0.6, linestyle=":")
    ax2.set_xlabel("Anchor word Zipf frequency")
    ax2.set_ylabel("LoRA change in d_en")
    ax2.set_title("Does anchor frequency predict LoRA responsiveness?")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "lora_word_analysis.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=6)
    args = parser.parse_args()

    rows = run_lora_word_analysis(args.layer)
    save_csv(rows)
    save_plot(rows, args.layer)
    print("\nLoRA word analysis complete.")


if __name__ == "__main__":
    main()
