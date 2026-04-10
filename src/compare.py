"""
Cross-model comparison figures for the final paper.

Generates:
  results/compare_patch.png   — side-by-side mean patch_effect by layer (mBERT vs XLM-R)
  results/compare_flattening.png — per-language delta at peak layer, both models side-by-side

Usage:
    python src/compare.py
"""

import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

RESULTS_DIR = "results"

MBERT_NAME = "bert-base-multilingual-cased"
XLMR_NAME = "xlm-roberta-large"

MBERT_LAYERS = 12
XLMR_LAYERS = 24

# Peak flattening layers (from d_en analysis)
MBERT_PEAK = 6
XLMR_PEAK = 18

COLORS = {
    "untranslatable": "#d62728",
    "control": "#1f77b4",
}


def load_patch(model_name):
    path = os.path.join(RESULTS_DIR, f"patch_effects_{model_name}.csv")
    df = pd.read_csv(path)
    return df


def load_d_en(model_name):
    path = os.path.join(RESULTS_DIR, f"d_en_{model_name}.csv")
    df = pd.read_csv(path)
    return df


def make_patch_comparison():
    mbert_df = load_patch(MBERT_NAME)
    xlmr_df = load_patch(XLMR_NAME)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    fig.suptitle("Activation Patching: Mean Patch Effect by Layer", fontsize=14, fontweight="bold")

    datasets = [
        (mbert_df, MBERT_LAYERS, "mBERT (bert-base-multilingual-cased)", axes[0]),
        (xlmr_df, XLMR_LAYERS, "XLM-R Large (xlm-roberta-large)", axes[1]),
    ]

    for df, n_layers, title, ax in datasets:
        summary = df.groupby(["layer", "category"])["patch_effect"].mean().reset_index()
        for cat in ["untranslatable", "control"]:
            sub = summary[summary["category"] == cat].sort_values("layer")
            ax.plot(sub["layer"], sub["patch_effect"],
                    color=COLORS[cat], label=cat.capitalize(), linewidth=2, marker="o", markersize=3)
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Mean Patch Effect (baseline_d_en − patched_d_en)")
        ax.legend()
        ax.set_xticks(range(1, n_layers + 1))
        ax.tick_params(axis="x", labelsize=7)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "compare_patch.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def make_flattening_comparison():
    """Per-language delta at peak layer for both models, languages shared across both."""
    mbert_df = load_d_en(MBERT_NAME)
    xlmr_df = load_d_en(XLMR_NAME)

    def compute_delta(df, peak_layer, categories=("untranslatable", "control")):
        """Returns dict lang -> delta at peak_layer."""
        layer_col = "layer" if "layer" in df.columns else None
        if layer_col is None:
            print(f"  WARNING: no 'layer' column in {df.columns.tolist()}")
            return {}
        sub = df[df[layer_col] == peak_layer]
        result = {}
        for lang in sub["lang"].unique():
            lang_sub = sub[sub["lang"] == lang]
            unt = lang_sub[lang_sub["category"] == "untranslatable"]["d_en"].mean()
            ctrl = lang_sub[lang_sub["category"] == "control"]["d_en"].mean()
            if not (np.isnan(unt) or np.isnan(ctrl)):
                result[lang] = unt - ctrl
        return result

    mbert_delta = compute_delta(mbert_df, MBERT_PEAK)
    xlmr_delta = compute_delta(xlmr_df, XLMR_PEAK)

    # Languages present in both models (mbert_ok languages)
    shared_langs = sorted(set(mbert_delta) & set(xlmr_delta))
    if not shared_langs:
        print("No shared languages found between models — check CSV column names.")
        print(f"mBERT languages: {sorted(mbert_delta.keys())}")
        print(f"XLM-R languages: {sorted(xlmr_delta.keys())}")
        return

    mbert_vals = [mbert_delta[l] for l in shared_langs]
    xlmr_vals = [xlmr_delta[l] for l in shared_langs]

    x = np.arange(len(shared_langs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 5))
    bars_m = ax.bar(x - width / 2, mbert_vals, width, label=f"mBERT (L{MBERT_PEAK})",
                    color="#ff7f0e", alpha=0.85)
    bars_x = ax.bar(x + width / 2, xlmr_vals, width, label=f"XLM-R (L{XLMR_PEAK})",
                    color="#2ca02c", alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(shared_langs, fontsize=10)
    ax.set_xlabel("Language")
    ax.set_ylabel("Δ (mean d_en untranslatable − control)")
    ax.set_title("Per-Language Flattening (Δ < 0 = untranslatables closer to English)",
                 fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "compare_flattening.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def make_patch_depth_normalized():
    """
    Normalized-depth overlay: mBERT and XLM-R patch effects on the same x-axis
    scaled to [0, 1] fraction of model depth. Untranslatables only.
    """
    mbert_df = load_patch(MBERT_NAME)
    xlmr_df = load_patch(XLMR_NAME)

    fig, ax = plt.subplots(figsize=(8, 5))

    for df, n_layers, label, color in [
        (mbert_df, MBERT_LAYERS, "mBERT", "#ff7f0e"),
        (xlmr_df, XLMR_LAYERS, "XLM-R", "#2ca02c"),
    ]:
        sub = df[df["category"] == "untranslatable"]
        summary = sub.groupby("layer")["patch_effect"].mean().reset_index()
        summary["depth_frac"] = (summary["layer"] - 1) / (n_layers - 1)
        ax.plot(summary["depth_frac"], summary["patch_effect"],
                color=color, label=label, linewidth=2, marker="o", markersize=4)

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Relative Depth (fraction of model layers)")
    ax.set_ylabel("Mean Patch Effect (untranslatables)")
    ax.set_title("English Routing Depth Profile: mBERT vs. XLM-R\n(Untranslatables only, x-axis normalized to model depth)",
                 fontsize=11)
    ax.legend()
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "compare_patch_normalized.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("Generating cross-model comparison figures...")
    make_patch_comparison()
    make_flattening_comparison()
    make_patch_depth_normalized()
    print("Done.")
