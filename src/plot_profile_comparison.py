"""
Four-model Δ_L layer-profile comparison figure for the paper.

2×2 grid: Llama-3-8B (multilingual), Aya-8B (multilingual),
          Mistral-7B (English-centric), Gemma-7B (English-centric).

Each panel: Δ_L curve with 95% bootstrap CI band + significance markers.
Top row crimson (flattening present), bottom row steelblue (absent/reversed).

Output: results/profile_comparison.pdf
Usage:  python src/plot_profile_comparison.py
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

RESULTS = "results"

PANELS = [
    # (model_key, safe_name, display_label, row, col, color, has_pattern)
    ("llama3",  "meta-llama_Meta-Llama-3-8B",     "Llama-3-8B\n(multilingual)",  0, 0, "#b22222", True),
    ("aya",     "CohereForAI_aya-expanse-8b",      "Aya Expanse 8B\n(multilingual)", 0, 1, "#b22222", True),
    ("mistral", "mistralai_Mistral-7B-v0.1",       "Mistral-7B\n(English-centric)", 1, 0, "#3a78b5", False),
    ("gemma",   "google_gemma-7b",                 "Gemma-7B\n(English-centric)",   1, 1, "#3a78b5", False),
]


def load_stats(safe_name):
    path = os.path.join(RESULTS, f"stats_{safe_name}.csv")
    if not os.path.exists(path):
        print(f"WARNING: {path} not found — skipping panel", file=sys.stderr)
        return None
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "layer":    int(r["layer"]),
                "delta":    float(r["delta"]),
                "ci_lo":    float(r["ci_lo"]),
                "ci_hi":    float(r["ci_hi"]),
                "p_perm":   float(r["p_perm"]),
            })
    return rows


def draw_panel(ax, rows, label, color, has_pattern):
    layers = [r["layer"] for r in rows]
    deltas = [r["delta"] for r in rows]
    ci_lo  = [r["ci_lo"] for r in rows]
    ci_hi  = [r["ci_hi"] for r in rows]
    p_vals = [r["p_perm"] for r in rows]

    ax.axhline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.6)
    ax.fill_between(layers, ci_lo, ci_hi, alpha=0.18, color=color)
    ax.plot(layers, deltas, color=color, linewidth=1.8, marker="o",
            markersize=3.5, zorder=3)

    # Significance markers
    for l, d, p in zip(layers, deltas, p_vals):
        if p < 0.05:
            sym = "***" if p < 0.001 else "**" if p < 0.01 else "*"
            offset = abs(max(ci_hi) - min(ci_lo)) * 0.08
            ypos = d - offset if d < 0 else d + offset * 0.5
            ax.text(l, ypos, sym, ha="center", va="top" if d < 0 else "bottom",
                    fontsize=7, color=color, fontweight="bold")

    ax.set_title(label, fontsize=10, pad=4)
    ax.tick_params(labelsize=8)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
    ax.grid(alpha=0.15, which="major")

    # Shared y-range hint
    ax.set_ylim(-0.16, 0.14)


def main():
    # ACL textwidth ≈ 6.8 in; use full width for this key figure
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.0),
                             sharex=False, sharey=True)
    fig.subplots_adjust(hspace=0.38, wspace=0.08)

    for model_key, safe_name, label, row, col, color, has_pattern in PANELS:
        rows = load_stats(safe_name)
        ax = axes[row][col]
        if rows is None:
            ax.set_visible(False)
            continue
        draw_panel(ax, rows, label, color, has_pattern)

        # Axis labels only on edges
        if row == 1:
            ax.set_xlabel("Layer", fontsize=9)
        if col == 0:
            ax.set_ylabel("Δ$_L$ (unt − ctrl)", fontsize=9)

    # Shared legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="#b22222", linewidth=2,
               label="multilingual (flattening present)"),
        Line2D([0], [0], color="#3a78b5", linewidth=2,
               label="English-centric (absent / reversed)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center",
               ncol=2, fontsize=8.5, frameon=True,
               bbox_to_anchor=(0.5, -0.02))

    out = os.path.join(RESULTS, "profile_comparison.pdf")
    fig.savefig(out, dpi=250, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
