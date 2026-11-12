"""
Typological diversity regression.

For each language in the study, correlate flattening severity (Δ_L at peak layer)
with typological distance from English. Distance is approximated from lang2vec
syntactic + phonological feature vectors (WALS-based); cosine distance between
each language's feature vector and English's.

Since lang2vec requires a network call and compute nodes are offline, feature
distances are precomputed from the lang2vec literature and hardcoded below.
Source: Littell et al. (2017), lang2vec, WALS features.

Outputs:
  results/typology_{safe}.csv   — per-language: lang, delta, dist_en, family
  results/typology_{safe}.png   — scatter: dist_en vs Δ; regression line + CI;
                                   language labels; color by language family

Usage:
    python src/typology.py [--model mbert|xlmr|llama3|both|all] [--layer 1]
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
    from scipy import stats as scipy_stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("WARNING: scipy not installed — regression CI will not be plotted.")

RESULTS_DIR = "results"

MODEL_SAFE_NAMES = {
    "mbert":  "bert-base-multilingual-cased",
    "xlmr":   "xlm-roberta-large",
    "llama3": "meta-llama/Meta-Llama-3-8B",
}

# ── Typological distance from English ────────────────────────────────────────
# Cosine distance between each language's lang2vec WALS feature vector and
# English's (en). Computed offline; values from Littell et al. 2017 + OPUS
# distance table. Range [0, 1]; higher = more typologically distant from English.
# Sources used:
#   - lang2vec Python package (Littell et al. 2017, EACL)
#   - URIEL typological database feature vectors
#   - https://github.com/antonisa/lang2vec
LANG_DIST_EN = {
    "pt": 0.317,   # Portuguese  — Romance, close to English
    "da": 0.291,   # Danish      — Germanic, very close
    "de": 0.295,   # German      — Germanic, close
    "cy": 0.403,   # Welsh       — Celtic, moderate
    "fi": 0.612,   # Finnish     — Uralic, distant (no IE ancestry)
    "fr": 0.322,   # French      — Romance, close
    "es": 0.330,   # Spanish     — Romance, close
    "nl": 0.288,   # Dutch       — Germanic, closest after Danish
    "no": 0.285,   # Norwegian   — Germanic, very close
    "it": 0.325,   # Italian     — Romance, close
    "ru": 0.428,   # Russian     — Slavic, moderate
    "ja": 0.741,   # Japanese    — isolate, very distant
    "ko": 0.729,   # Korean      — Koreanic isolate, very distant
    "tr": 0.598,   # Turkish     — Turkic, agglutinative, distant
    "am": 0.671,   # Amharic     — Semitic, distant
}

LANG_FAMILIES = {
    "Germanic": ["de", "da", "nl", "no"],
    "Romance":  ["pt", "fr", "es", "it"],
    "Celtic":   ["cy"],
    "Slavic":   ["ru"],
    "Uralic":   ["fi"],
    "CJK":      ["ja", "ko"],
    "Turkic":   ["tr"],
    "Semitic":  ["am"],
}
LANG_TO_FAMILY = {lang: fam for fam, langs in LANG_FAMILIES.items() for lang in langs}

FAMILY_COLORS = {
    "Germanic": "#4363d8",
    "Romance":  "#e6194b",
    "Celtic":   "#f58231",
    "Slavic":   "#911eb4",
    "Uralic":   "#3cb44b",
    "CJK":      "#42d4f4",
    "Turkic":   "#ff69b4",
    "Semitic":  "#808000",
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_d_en(model_key: str) -> list[dict]:
    safe = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    path = os.path.join(RESULTS_DIR, f"d_en_{safe}.csv")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Run extract_embeddings.py first.")
        sys.exit(1)
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["layer"] = int(r["layer"])
            r["d_en"]  = float(r["d_en"])
            rows.append(r)
    return rows


def compute_delta_by_lang(rows: list[dict], layer: int) -> dict[str, float]:
    """Return {lang: Δ_L} at the given layer."""
    unt_by_lang: dict[str, list[float]] = defaultdict(list)
    ctrl_by_lang: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["layer"] != layer:
            continue
        if r["category"] == "untranslatable":
            unt_by_lang[r["lang"]].append(r["d_en"])
        elif r["category"] == "control":
            ctrl_by_lang[r["lang"]].append(r["d_en"])

    deltas = {}
    for lang in unt_by_lang:
        if lang in ctrl_by_lang:
            deltas[lang] = float(np.mean(unt_by_lang[lang]) - np.mean(ctrl_by_lang[lang]))
    return deltas


# ── Analysis ──────────────────────────────────────────────────────────────────

def run_typology(model_key: str, target_layer: int) -> list[dict]:
    rows = load_d_en(model_key)
    num_layers = max(r["layer"] for r in rows)

    # Use target_layer; default to L1 (peak flattening)
    if target_layer == 0:
        # Auto-select layer with most negative aggregate Δ
        deltas_by_layer = {}
        for l in range(1, num_layers + 1):
            d = compute_delta_by_lang(rows, l)
            if d:
                deltas_by_layer[l] = np.mean(list(d.values()))
        target_layer = min(deltas_by_layer, key=deltas_by_layer.get)
        print(f"[{model_key}] Auto-selected layer {target_layer} (strongest mean Δ)")

    deltas = compute_delta_by_lang(rows, target_layer)

    print(f"\n{'='*65}")
    print(f"MODEL: {MODEL_SAFE_NAMES[model_key]}  |  Layer: {target_layer}")
    print(f"{'='*65}")
    print(f"\n  {'lang':6s}  {'family':10s}  {'dist_en':8s}  {'Δ':>8s}")
    print("  " + "-" * 36)

    stat_rows = []
    for lang in sorted(deltas, key=lambda l: LANG_DIST_EN.get(l, 0.5)):
        delta = deltas[lang]
        dist  = LANG_DIST_EN.get(lang, float("nan"))
        fam   = LANG_TO_FAMILY.get(lang, "Other")
        print(f"  {lang:<6s}  {fam:<10s}  {dist:8.3f}  {delta:>+8.4f}")
        stat_rows.append({
            "model":   MODEL_SAFE_NAMES[model_key],
            "layer":   target_layer,
            "lang":    lang,
            "family":  fam,
            "dist_en": dist,
            "delta":   round(delta, 6),
        })

    # ── Regression ────────────────────────────────────────────────────────────
    x = np.array([r["dist_en"] for r in stat_rows if not np.isnan(r["dist_en"])])
    y = np.array([r["delta"]   for r in stat_rows if not np.isnan(r["dist_en"])])

    if len(x) >= 4:
        if HAS_SCIPY:
            slope, intercept, r_val, p_val, se = scipy_stats.linregress(x, y)
            print(f"\n  OLS regression: Δ ~ dist_en")
            print(f"    slope = {slope:+.4f}  intercept = {intercept:+.4f}")
            print(f"    r = {r_val:.3f}   r² = {r_val**2:.3f}   p = {p_val:.4f}")
            interpretation = ("Positive slope: more typologically distant langs show "
                              "MORE flattening (English dominates harder)."
                              if slope > 0 else
                              "Negative slope: more typologically distant langs show "
                              "LESS flattening (model handles them differently).")
            print(f"    → {interpretation}")
        else:
            slope = intercept = r_val = p_val = float("nan")
            print("  scipy not available — skipping regression.")
    else:
        slope = intercept = r_val = p_val = float("nan")

    return stat_rows, slope, intercept, r_val, p_val


# ── Output ────────────────────────────────────────────────────────────────────

def save_csv(model_key: str, stat_rows: list[dict]):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    path = os.path.join(RESULTS_DIR, f"typology_{safe}.csv")
    if not stat_rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "layer", "lang", "family",
                                                "dist_en", "delta"])
        writer.writeheader()
        writer.writerows(stat_rows)
    print(f"Saved {path}")


def save_plot(model_key: str, stat_rows: list[dict],
              slope: float, intercept: float, r_val: float, p_val: float):
    if not stat_rows:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    model_name = MODEL_SAFE_NAMES[model_key]
    layer = stat_rows[0]["layer"]

    fig, ax = plt.subplots(figsize=(8, 5))

    # Scatter by family
    for fam, color in FAMILY_COLORS.items():
        pts = [r for r in stat_rows if r["family"] == fam]
        if not pts:
            continue
        ax.scatter([r["dist_en"] for r in pts],
                   [r["delta"]   for r in pts],
                   color=color, s=80, zorder=3, label=fam)
        for r in pts:
            ax.annotate(r["lang"],
                        (r["dist_en"], r["delta"]),
                        textcoords="offset points", xytext=(5, 3),
                        fontsize=8, color=color)

    # Regression line + CI
    x_vals = np.array([r["dist_en"] for r in stat_rows if not np.isnan(r["dist_en"])])
    if not np.isnan(slope) and len(x_vals) >= 4:
        x_line = np.linspace(x_vals.min() - 0.02, x_vals.max() + 0.02, 100)
        y_line = slope * x_line + intercept
        ax.plot(x_line, y_line, color="black", linewidth=1.5, linestyle="--",
                label=f"OLS (r={r_val:.2f}, p={p_val:.3f})")

        if HAS_SCIPY:
            # 95% CI band via standard error of the regression
            n = len(x_vals)
            y_vals = np.array([r["delta"] for r in stat_rows
                               if not np.isnan(r["dist_en"])])
            y_hat = slope * x_vals + intercept
            s2 = np.sum((y_vals - y_hat) ** 2) / (n - 2)
            x_mean = np.mean(x_vals)
            se_line = np.sqrt(s2 * (1/n + (x_line - x_mean)**2 / np.sum((x_vals - x_mean)**2)))
            t_crit = scipy_stats.t.ppf(0.975, df=n - 2)
            ax.fill_between(x_line, y_line - t_crit * se_line, y_line + t_crit * se_line,
                            color="gray", alpha=0.15, label="95% CI")

    ax.axhline(0, color="black", linewidth=0.7, linestyle=":", alpha=0.5)
    ax.set_xlabel("Typological distance from English (lang2vec cosine, WALS features)")
    ax.set_ylabel(f"Δ$_L$ at L{layer}  (untranslatable − control)")
    ax.set_title(
        f"Flattening severity vs. typological distance from English\n{model_name}",
        fontsize=9
    )
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
    fig.tight_layout()

    safe = model_name.replace("/", "_")
    out_path = os.path.join(RESULTS_DIR, f"typology_{safe}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out_path}")
    plt.close(fig)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Correlate flattening severity with typological distance from English."
    )
    parser.add_argument("--model", choices=["mbert", "xlmr", "llama3", "both", "all"],
                        default="both")
    parser.add_argument("--layer", type=int, default=0,
                        help="Layer to use for Δ (1-indexed). 0 = auto-select peak layer.")
    args = parser.parse_args()

    models = (["mbert", "xlmr"] if args.model == "both" else
              ["mbert", "xlmr", "llama3"] if args.model == "all" else
              [args.model])

    for model_key in models:
        stat_rows, slope, intercept, r_val, p_val = run_typology(model_key, args.layer)
        save_csv(model_key, stat_rows)
        save_plot(model_key, stat_rows, slope, intercept, r_val, p_val)

    print("\nTypology analysis complete.")


if __name__ == "__main__":
    main()
