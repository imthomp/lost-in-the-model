"""
English subword coverage analysis for monolingual BERT models.

Tests whether the monolingual comparison result (7/10 monolingual BERTs show
MORE flattening than mBERT) can be explained by English-vocabulary impoverishment:
models that fragment English anchor words into many subword pieces have
"compressed" English anchor representations, which may cause higher Δ_L.

Hypothesis: higher mean subwords per English anchor word → more flattening
(more negative mono_delta) in the monolingual model.

Uses HF_HUB_OFFLINE-compatible tokenizer loading (tokenizers are CPU-only,
no forward pass needed).

Outputs:
  results/subword_coverage.csv   — per model: lang, mono_model, mean_subwords,
                                   frac_split, mono_delta, mbert_delta
  results/subword_coverage.png   — scatter: mean_subwords vs. mono_delta

Usage:
    python src/subword_coverage.py
"""

import csv
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR    = "data"
RESULTS_DIR = "results"

MONO_MODELS = {
    "pt": "neuralmind/bert-base-portuguese-cased",
    "fr": "camembert-base",
    "de": "dbmdz/bert-base-german-cased",
    "nl": "GroNLP/bert-base-dutch-cased",
    "fi": "TurkuNLP/bert-base-finnish-cased-v1",
    "ru": "DeepPavlov/rubert-base-cased",
    "es": "dccuchile/bert-base-spanish-wwm-cased",
    "da": "Maltehb/danish-bert-botxo",
    "it": "dbmdz/bert-base-italian-cased",
    "no": "NbAiLab/nb-bert-base",
}

MBERT_NAME = "bert-base-multilingual-cased"
AYA_NAME   = "CohereForAI/aya-expanse-8b"


def load_anchors():
    """Return list of unique English anchor words (deduplicated)."""
    anchors = set()
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["category"] in ("untranslatable", "control") and r["anchor"]:
                anchors.add(r["anchor"].strip().lower())
    return sorted(anchors)


def load_lang_anchors():
    """Return {lang: [anchor, ...]} for each language in MONO_MODELS."""
    lang_anchors = defaultdict(set)
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["category"] in ("untranslatable", "control") and r["anchor"]:
                lang_anchors[r["lang"]].add(r["anchor"].strip().lower())
    return {lang: sorted(anchors) for lang, anchors in lang_anchors.items()}


def count_subwords(tokenizer, word):
    """Return number of subword tokens for a single word (no special tokens)."""
    tokens = tokenizer.tokenize(word)
    return max(1, len(tokens))


def compute_coverage(tokenizer, anchors):
    """
    Given a tokenizer and list of English anchor words, compute:
      mean_subwords  — average pieces per word
      frac_split     — fraction of words that split into >1 piece
    """
    counts = [count_subwords(tokenizer, w) for w in anchors]
    mean_sw   = float(np.mean(counts))
    frac_split = float(np.mean([c > 1 for c in counts]))
    return mean_sw, frac_split


def load_monolingual_deltas():
    """Return {lang: (mono_delta, mbert_delta)} from existing CSV."""
    path = os.path.join(RESULTS_DIR, "monolingual_compare.csv")
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["lang"]] = (float(r["mono_delta"]), float(r["mbert_delta"]))
    return out


def load_aya_delta(layer=6):
    """Return mean Aya Δ_L at given layer from stats CSV."""
    path = os.path.join(RESULTS_DIR, "stats_CohereForAI_aya-expanse-8b.csv")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) == layer:
                return float(r["delta"])
    return None


def run():
    from transformers import AutoTokenizer
    from scipy import stats as scipy_stats

    all_anchors = load_anchors()
    lang_anchors = load_lang_anchors()
    deltas = load_monolingual_deltas()

    print(f"Total unique English anchors: {len(all_anchors)}")

    # mBERT baseline
    print(f"\nLoading mBERT tokenizer ({MBERT_NAME}) ...")
    mbert_tok = AutoTokenizer.from_pretrained(MBERT_NAME)
    mbert_mean, mbert_frac = compute_coverage(mbert_tok, all_anchors)
    print(f"  mBERT mean subwords: {mbert_mean:.3f}  frac_split: {mbert_frac:.3f}")

    # Aya Expanse 8B tokenizer — multilingual-by-design, should have good English coverage
    aya_mean, aya_frac, aya_delta = None, None, None
    aya_delta = load_aya_delta(layer=6)
    try:
        print(f"\nLoading Aya tokenizer ({AYA_NAME}) ...")
        aya_tok = AutoTokenizer.from_pretrained(AYA_NAME)
        aya_mean, aya_frac = compute_coverage(aya_tok, all_anchors)
        print(f"  Aya mean subwords: {aya_mean:.3f}  frac_split: {aya_frac:.3f}"
              + (f"  Aya_delta={aya_delta:+.4f}" if aya_delta is not None else ""))
    except Exception as e:
        print(f"  Aya tokenizer not available: {e}")

    rows = []
    for lang, model_name in sorted(MONO_MODELS.items()):
        if lang not in deltas:
            print(f"  [{lang}] no delta in monolingual_compare.csv, skipping")
            continue

        print(f"\n[{lang}] Loading {model_name} ...")
        try:
            tok = AutoTokenizer.from_pretrained(model_name)
        except Exception as e:
            print(f"  ERROR loading tokenizer: {e}")
            continue

        # Use the anchors for this language's words
        anchors = lang_anchors.get(lang, all_anchors)
        mean_sw, frac_split = compute_coverage(tok, anchors)
        mono_delta, mbert_delta = deltas[lang]

        print(f"  mean_subwords={mean_sw:.3f}  frac_split={frac_split:.3f}  "
              f"mono_delta={mono_delta:+.4f}  mbert_delta={mbert_delta:+.4f}")

        rows.append({
            "lang":         lang,
            "mono_model":   model_name,
            "mean_subwords": round(mean_sw, 4),
            "frac_split":   round(frac_split, 4),
            "mono_delta":   round(mono_delta, 6),
            "mbert_delta":  round(mbert_delta, 6),
            "n_anchors":    len(anchors),
        })

    if not rows:
        print("No rows produced.")
        return

    # Correlations
    xs_mean = [r["mean_subwords"] for r in rows]
    xs_frac = [r["frac_split"]    for r in rows]
    ys      = [r["mono_delta"]    for r in rows]

    print(f"\n{'='*60}")
    print(f"Subword coverage vs. monolingual Δ_L (n={len(rows)} languages):")
    r_m, p_m = scipy_stats.pearsonr(xs_mean, ys)
    r_f, p_f = scipy_stats.pearsonr(xs_frac, ys)
    sp_m, sp_mp = scipy_stats.spearmanr(xs_mean, ys)
    sp_f, sp_fp = scipy_stats.spearmanr(xs_frac, ys)
    print(f"  mean_subwords: Pearson r={r_m:.3f} (p={p_m:.3f})  "
          f"Spearman ρ={sp_m:.3f} (p={sp_mp:.3f})")
    print(f"  frac_split:    Pearson r={r_f:.3f} (p={p_f:.3f})  "
          f"Spearman ρ={sp_f:.3f} (p={sp_fp:.3f})")

    if p_m < 0.05 or sp_mp < 0.05:
        print("  → Significant: more English fragmentation → more flattening")
        print("    Supports dual-mechanism story (vocabulary impoverishment in mono)")
    else:
        print("  → No significant correlation (p≥0.05)")
        print("    English vocabulary impoverishment does not explain mono result")

    print(f"\n  mBERT baseline: mean_subwords={mbert_mean:.3f}  frac_split={mbert_frac:.3f}")
    mono_means = [r["mean_subwords"] for r in rows]
    print(f"  Monolingual range: {min(mono_means):.3f}–{max(mono_means):.3f} "
          f"(mean {np.mean(mono_means):.3f})")

    # Per-language table
    print(f"\n  {'lang':4s}  {'mean_sw':8s}  {'frac_sp':8s}  {'mono_Δ':8s}  model")
    for r in sorted(rows, key=lambda x: x["mean_subwords"]):
        print(f"  {r['lang']:4s}  {r['mean_subwords']:8.3f}  {r['frac_split']:8.3f}  "
              f"{r['mono_delta']:+8.4f}  {r['mono_model']}")

    # Aya comparison note
    if aya_mean is not None and aya_delta is not None:
        print(f"\n  Aya Expanse 8B tokenizer (multilingual-balanced):")
        print(f"    mean_subwords={aya_mean:.3f}  frac_split={aya_frac:.3f}  Δ_L={aya_delta:+.4f}")
        mono_mean_avg = float(np.mean([r["mean_subwords"] for r in rows]))
        if aya_mean < mono_mean_avg:
            print(f"    → Aya tokenizer less fragmented than monolingual average ({mono_mean_avg:.3f})")
            print(f"      Consistent with Aya's positive Δ (anti-flattening): richer English anchor")
            print(f"      representation → untranslatables maintain more distance from English anchors.")

    save_csv(rows)
    save_plot(rows, xs_mean, xs_frac, ys,
              mbert_mean, mbert_frac, r_m, p_m, r_f, p_f,
              aya_mean, aya_frac, aya_delta)
    print("\nSubword coverage analysis complete.")


def save_csv(rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "subword_coverage.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["lang", "mono_model", "mean_subwords",
                           "frac_split", "mono_delta", "mbert_delta", "n_anchors"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {path}")


def save_plot(rows, xs_mean, xs_frac, ys,
              mbert_mean, mbert_frac, r_m, p_m, r_f, p_f,
              aya_mean=None, aya_frac=None, aya_delta=None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    langs = [r["lang"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Panel 1: mean_subwords vs. mono_delta
    ax1.scatter(xs_mean, ys, color="crimson", alpha=0.8, s=60, zorder=3,
                label="Monolingual BERT")
    for x, y, l in zip(xs_mean, ys, langs):
        ax1.annotate(l, (x, y), textcoords="offset points",
                     xytext=(4, 3), fontsize=8)
    if len(xs_mean) > 2:
        m, b = np.polyfit(xs_mean, ys, 1)
        xr = np.linspace(min(xs_mean), max(xs_mean), 50)
        ax1.plot(xr, m*xr+b, "k--", linewidth=1, alpha=0.6)
    # mBERT as reference vertical line
    ax1.axvline(mbert_mean, color="steelblue", linewidth=1.2, linestyle=":",
                label=f"mBERT ({mbert_mean:.2f})")
    # Aya data point
    if aya_mean is not None and aya_delta is not None:
        ax1.scatter([aya_mean], [aya_delta], color="forestgreen", s=120,
                    marker="*", zorder=5, label=f"Aya Expanse 8B ({aya_mean:.2f})")
        ax1.annotate("Aya", (aya_mean, aya_delta),
                     textcoords="offset points", xytext=(4, 3),
                     fontsize=8, color="forestgreen", fontweight="bold")
    ax1.axhline(0, color="gray", linewidth=0.6, linestyle=":")
    ax1.set_xlabel("Mean subword pieces per English anchor (monolingual tokenizer)")
    ax1.set_ylabel("Monolingual / model Δ_L at L6")
    ax1.set_title(f"English vocab fragmentation vs. flattening\nr={r_m:.3f} p={p_m:.3f}")
    ax1.legend(fontsize=8)

    # Panel 2: frac_split vs. mono_delta
    ax2.scatter(xs_frac, ys, color="darkorange", alpha=0.8, s=60, zorder=3)
    for x, y, l in zip(xs_frac, ys, langs):
        ax2.annotate(l, (x, y), textcoords="offset points",
                     xytext=(4, 3), fontsize=8)
    if len(xs_frac) > 2:
        m2, b2 = np.polyfit(xs_frac, ys, 1)
        xr2 = np.linspace(min(xs_frac), max(xs_frac), 50)
        ax2.plot(xr2, m2*xr2+b2, "k--", linewidth=1, alpha=0.6)
    ax2.axvline(mbert_frac, color="steelblue", linewidth=1.2, linestyle=":",
                label=f"mBERT ({mbert_frac:.2f})")
    ax2.axhline(0, color="gray", linewidth=0.6, linestyle=":")
    ax2.set_xlabel("Fraction of English anchors split into >1 piece")
    ax2.set_ylabel("Monolingual Δ_L at L6")
    ax2.set_title(f"Anchor OOV fraction vs. flattening\nr={r_f:.3f} p={p_f:.3f}")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "subword_coverage.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)


if __name__ == "__main__":
    run()
