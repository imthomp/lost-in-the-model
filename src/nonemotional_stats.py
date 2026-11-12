"""
Non-emotional universal control robustness check.

Compares untranslatable vs. nonemotional_universal d_en at Llama-3 L26,
as an alternative to the emotion-word controls that may carry affective-
universality confound.

Reads:  results/d_en_meta-llama_Meta-Llama-3-8B.csv
Output: results/nonemotional_stats.json  (headline numbers for macros)
        results/nonemotional_profile.pdf  (layer profile: unt vs nonemot)

Usage: python src/nonemotional_stats.py
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

RESULTS = "results"
MODEL   = "meta-llama_Meta-Llama-3-8B"
TARGET_LAYER = 26


def load_d_en(category_filter=None):
    path = os.path.join(RESULTS, f"d_en_{MODEL}.csv")
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if category_filter and r["category"] not in category_filter:
                continue
            r["layer"] = int(r["layer"])
            r["d_en"]  = float(r["d_en"])
            rows.append(r)
    return rows


def delta_at_layer(rows, layer, cat_a="untranslatable", cat_b="nonemotional_universal"):
    a = np.array([r["d_en"] for r in rows if r["layer"] == layer and r["category"] == cat_a])
    b = np.array([r["d_en"] for r in rows if r["layer"] == layer and r["category"] == cat_b])
    if len(a) == 0 or len(b) == 0:
        return None, None, None
    delta = float(np.mean(a) - np.mean(b))
    # Permutation test
    rng = np.random.default_rng(42)
    combined = np.concatenate([a, b])
    n_a = len(a)
    n_perm = 10_000
    perm_deltas = np.empty(n_perm)
    for i in range(n_perm):
        rng.shuffle(combined)
        perm_deltas[i] = np.mean(combined[:n_a]) - np.mean(combined[n_a:])
    p = float(np.mean(perm_deltas >= delta))
    # Cohen's d
    pooled_sd = float(np.std(np.concatenate([a, b]), ddof=1))
    d = delta / pooled_sd if pooled_sd > 0 else float("nan")
    return delta, p, d


def main():
    rows = load_d_en({"untranslatable", "nonemotional_universal", "control"})
    if not any(r["category"] == "nonemotional_universal" for r in rows):
        print("ERROR: no nonemotional_universal rows found. Run extract_embeddings first.")
        sys.exit(1)

    # Layer 26 headline comparison
    delta, p, d = delta_at_layer(rows, TARGET_LAYER)
    n_unt   = sum(1 for r in rows if r["layer"] == TARGET_LAYER and r["category"] == "untranslatable")
    n_nem   = sum(1 for r in rows if r["layer"] == TARGET_LAYER and r["category"] == "nonemotional_universal")

    print(f"\nNon-emotional universal control check (Llama-3 L{TARGET_LAYER})")
    print(f"  untranslatable n={n_unt}, nonemotional n={n_nem}")
    print(f"  delta={delta:+.4f}  p={p:.4f}  d={d:+.3f}")

    # Also compare against original emotion controls
    delta_orig, p_orig, d_orig = delta_at_layer(rows, TARGET_LAYER,
                                                 cat_a="untranslatable", cat_b="control")
    print(f"\n  vs. emotion controls: delta={delta_orig:+.4f}  p={p_orig:.4f}  d={d_orig:+.3f}")

    out = {
        "layer": TARGET_LAYER,
        "n_untranslatable": n_unt,
        "n_nonemotional":   n_nem,
        "delta_nonemot":    round(delta, 4) if delta is not None else None,
        "p_nonemot":        round(p, 4)     if p     is not None else None,
        "d_nonemot":        round(d, 4)     if d     is not None else None,
        "delta_emot":       round(delta_orig, 4) if delta_orig is not None else None,
        "p_emot":           round(p_orig, 4)     if p_orig    is not None else None,
        "d_emot":           round(d_orig, 4)     if d_orig    is not None else None,
    }
    out_path = os.path.join(RESULTS, "nonemotional_stats.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}")

    # Layer profile plot (unt vs nonemotional across all layers)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        layers = sorted(set(r["layer"] for r in rows))
        deltas_nem, deltas_em = [], []
        for l in layers:
            d_nem, _, _ = delta_at_layer(rows, l)
            d_em,  _, _ = delta_at_layer(rows, l, cat_b="control")
            deltas_nem.append(d_nem if d_nem is not None else float("nan"))
            deltas_em.append(d_em  if d_em  is not None else float("nan"))

        fig, ax = plt.subplots(figsize=(6.8, 3.5))
        ax.axhline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.5)
        ax.plot(layers, deltas_em,  color="#b22222", linewidth=1.8,
                marker="o", markersize=4, label="vs. emotion controls (original)")
        ax.plot(layers, deltas_nem, color="#2c7bb6", linewidth=1.8,
                marker="s", markersize=4, label="vs. non-emotional universals")
        ax.set_xlabel("Layer", fontsize=11)
        ax.set_ylabel("Δ$_L$ (untranslatable − control)", fontsize=11)
        ax.set_title("Non-emotional universal control check (Llama-3-8B)", fontsize=11)
        ax.legend(fontsize=9)
        ax.tick_params(labelsize=9)
        ax.grid(alpha=0.15)
        fig.tight_layout()
        plot_path = os.path.join(RESULTS, "nonemotional_profile.pdf")
        fig.savefig(plot_path, bbox_inches="tight")
        print(f"Saved {plot_path}")
    except ImportError:
        print("matplotlib not available — skipping plot")


if __name__ == "__main__":
    main()
