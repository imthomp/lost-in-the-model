"""
Qualitative case study: Portuguese words at Llama-3 L1–32.

Three lines:
  - saudade individually (thick crimson, labeled)
  - mean of all Portuguese untranslatables (dashed crimson)
  - mean of all Portuguese controls (steel, dashed)

Phase shading marks input-routing, middle, output-preparation zones.
Output: results/saudade_profile.pdf
"""
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

RESULTS = "results"
MODEL   = "meta-llama_Meta-Llama-3-8B"

CRIMSON   = "#b22222"
STEEL     = "#3a78b5"
MIDGRAY   = "#888888"

# Phase boundaries (Llama-3-8B, 32 layers)
PHASES = [
    (1,  2,  "#f5e6c8", "input-routing"),   # warm amber, very light
    (10, 20, "#e8f0e8", "middle"),           # very light green
    (21, 31, "#e8eef5", "output-prep"),      # very light blue
]

def load():
    words = list(csv.DictReader(
        open(os.path.join("data", "words.csv")),
        fieldnames=["word", "lang", "anchor", "category", "mbert_ok"]
    ))
    pt_unt  = {w["word"] for w in words if w["lang"] == "pt" and w["category"] == "untranslatable"}
    pt_ctrl = {w["word"] for w in words if w["lang"] == "pt" and w["category"] == "control"}

    rows = list(csv.DictReader(open(
        os.path.join(RESULTS, f"d_en_{MODEL}.csv")
    )))

    by_word = defaultdict(dict)
    for r in rows:
        by_word[r["word"]][int(r["layer"])] = float(r["d_en"])

    layers = sorted({int(r["layer"]) for r in rows})
    return by_word, pt_unt, pt_ctrl, layers


def group_mean(by_word, word_set, layers):
    vals = []
    for l in layers:
        pts = [by_word[w][l] for w in word_set if l in by_word[w]]
        vals.append(np.mean(pts) if pts else float("nan"))
    return np.array(vals)


def main():
    by_word, pt_unt, pt_ctrl, layers = load()
    x = np.array(layers)

    saudade_y = np.array([by_word["saudade"].get(l, float("nan")) for l in layers])
    unt_mean  = group_mean(by_word, pt_unt, layers)
    ctrl_mean = group_mean(by_word, pt_ctrl, layers)

    fig, ax = plt.subplots(figsize=(6.8, 2.4))

    # Phase shading — labels at top of axes in axis-fraction y so they never hit data
    for lo, hi, color, label in PHASES:
        ax.axvspan(lo - 0.5, hi + 0.5, color=color, alpha=0.55, zorder=0)
        ax.text((lo + hi) / 2, 0.97, label, ha="center", va="top",
                fontsize=7.5, color="#555555", style="italic", zorder=5,
                transform=ax.get_xaxis_transform())

    # Group means
    ax.plot(x, ctrl_mean, color=STEEL, linewidth=1.8, linestyle="--",
            label="PT controls (mean)", zorder=3)
    ax.plot(x, unt_mean, color=CRIMSON, linewidth=1.8, linestyle="--",
            label="PT untranslatables (mean)", zorder=3)

    # Saudade individually
    ax.plot(x, saudade_y, color=CRIMSON, linewidth=2.6, linestyle="-",
            label=r"$\it{saudade}$ (individual)", zorder=4)

    # Label saudade at L26
    l26_idx = layers.index(26)
    ax.annotate(
        r"$\it{saudade}$ (L26)",
        xy=(26, saudade_y[l26_idx]),
        xytext=(23.5, saudade_y[l26_idx] + 0.045),
        fontsize=8, color=CRIMSON,
        arrowprops=dict(arrowstyle="-", color=CRIMSON, lw=1.0),
        zorder=6,
    )

    # Gap annotation at L26
    gap_y = (ctrl_mean[l26_idx] + unt_mean[l26_idx]) / 2
    ax.annotate("", xy=(26, ctrl_mean[l26_idx]), xytext=(26, unt_mean[l26_idx]),
                arrowprops=dict(arrowstyle="<->", color="#444444", lw=1.1), zorder=5)
    ax.text(26.6, gap_y, r"$\Delta_L$", fontsize=8.5, va="center", color="#444444")

    ax.set_xlabel("Layer", fontsize=11)
    ax.set_ylabel(r"$d_{\mathrm{en}}$ (distance to English anchor)", fontsize=10)
    ax.set_title(
        r"Portuguese words in Llama-3-8B: $\it{saudade}$ and matched controls",
        fontsize=11
    )
    ax.set_xlim(0.5, 32.5)
    ax.set_ylim(0.22, 0.78)
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.15, zorder=1)

    legend = ax.legend(fontsize=8.5, loc="lower right", framealpha=0.9,
                       edgecolor="#cccccc")

    fig.tight_layout()
    out = os.path.join(RESULTS, "saudade_profile.pdf")
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
