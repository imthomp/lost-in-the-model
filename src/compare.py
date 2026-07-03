"""
Cross-model comparison figures for the paper.

Generates:
  results/compare_patch.png         — patch effect by layer (mBERT, XLM-R; Aya/Llama if available)
  results/compare_patch_normalized.png — normalized-depth overlay
  results/compare_flattening.png    — per-language Δ at peak layer, all 4 models side-by-side
  results/compare_regime.png        — training-regime dissociation: English-dominant vs.
                                      multilingual-balanced, mean Δ by layer

Usage:
    python src/compare.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

RESULTS_DIR = "results"

# Model metadata
MODELS = {
    "mbert": {
        "name":     "bert-base-multilingual-cased",
        "layers":   12,
        "peak":     6,
        "label":    "mBERT",
        "color":    "#ff7f0e",
        "regime":   "english_dominant",
    },
    "xlmr": {
        "name":     "xlm-roberta-large",
        "layers":   24,
        "peak":     18,
        "label":    "XLM-R Large",
        "color":    "#2ca02c",
        "regime":   "english_dominant",
    },
    "llama3": {
        "name":     "meta-llama_Meta-Llama-3-8B",
        "layers":   32,
        "peak":     1,
        "label":    "Llama-3-8B",
        "color":    "#9467bd",
        "regime":   "english_dominant",
    },
    "aya": {
        "name":     "CohereForAI_aya-expanse-8b",
        "layers":   32,
        "peak":     6,
        "label":    "Aya Expanse 8B",
        "color":    "#d62728",
        "regime":   "multilingual_balanced",
    },
}

COLORS = {
    "untranslatable": "#d62728",
    "control":        "#1f77b4",
}


def load_patch(model_name):
    path = os.path.join(RESULTS_DIR, f"patch_effects_{model_name}.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def load_d_en(model_name):
    path = os.path.join(RESULTS_DIR, f"d_en_{model_name}.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def compute_delta_by_lang(df, peak_layer):
    """Returns {lang: Δ} at peak_layer."""
    sub = df[df["layer"] == peak_layer]
    result = {}
    for lang in sub["lang"].unique():
        ldf = sub[sub["lang"] == lang]
        unt  = ldf[ldf["category"] == "untranslatable"]["d_en"].mean()
        ctrl = ldf[ldf["category"] == "control"]["d_en"].mean()
        if not (np.isnan(unt) or np.isnan(ctrl)):
            result[lang] = unt - ctrl
    return result


def compute_delta_by_layer(df):
    """Returns {layer: Δ} averaged over all languages."""
    result = {}
    for layer in sorted(df["layer"].unique()):
        sub  = df[df["layer"] == layer]
        unt  = sub[sub["category"] == "untranslatable"]["d_en"].mean()
        ctrl = sub[sub["category"] == "control"]["d_en"].mean()
        if not (np.isnan(unt) or np.isnan(ctrl)):
            result[int(layer)] = unt - ctrl
    return result


# ── Figure 1: patch effect by layer ──────────────────────────────────────────

def make_patch_comparison():
    available = [(k, v) for k, v in MODELS.items()
                 if load_patch(v["name"]) is not None]
    if not available:
        print("No patch_effects CSVs found — skipping patch comparison.")
        return

    ncols = len(available)
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 5), sharey=False)
    if ncols == 1:
        axes = [axes]
    fig.suptitle("Activation Patching: Mean Patch Effect by Layer",
                 fontsize=14, fontweight="bold")

    for ax, (key, meta) in zip(axes, available):
        df = load_patch(meta["name"])
        summary = df.groupby(["layer", "category"])["patch_effect"].mean().reset_index()
        for cat in ["untranslatable", "control"]:
            sub = summary[summary["category"] == cat].sort_values("layer")
            ax.plot(sub["layer"], sub["patch_effect"],
                    color=COLORS[cat], label=cat.capitalize(),
                    linewidth=2, marker="o", markersize=3)
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(meta["label"], fontsize=11)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Mean Patch Effect (baseline − patched d_en)")
        ax.legend()
        ax.set_xticks(range(1, meta["layers"] + 1, max(1, meta["layers"] // 8)))
        ax.tick_params(axis="x", labelsize=8)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "compare_patch.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ── Figure 2: per-language flattening, all 4 models ──────────────────────────

def make_flattening_comparison():
    dfs = {}
    for key, meta in MODELS.items():
        df = load_d_en(meta["name"])
        if df is not None:
            dfs[key] = df

    if not dfs:
        print("No d_en CSVs found.")
        return

    # Compute per-language Δ at each model's peak layer
    deltas = {}
    for key, df in dfs.items():
        deltas[key] = compute_delta_by_lang(df, MODELS[key]["peak"])

    # Languages present in ALL loaded models
    all_lang_sets = [set(d.keys()) for d in deltas.values()]
    shared_langs  = sorted(set.intersection(*all_lang_sets))
    if not shared_langs:
        # Fall back to union with NaN fill
        shared_langs = sorted(set.union(*all_lang_sets))

    keys    = list(dfs.keys())
    n_langs = len(shared_langs)
    n_models = len(keys)
    width   = 0.8 / n_models
    x       = np.arange(n_langs)

    fig, ax = plt.subplots(figsize=(max(12, n_langs * 0.55), 5))
    for i, key in enumerate(keys):
        meta = MODELS[key]
        vals = [deltas[key].get(l, np.nan) for l in shared_langs]
        offset = (i - (n_models - 1) / 2) * width
        ax.bar(x + offset, vals, width, label=f"{meta['label']} (L{meta['peak']})",
               color=meta["color"], alpha=0.85)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(shared_langs, fontsize=9, rotation=45, ha="right")
    ax.set_xlabel("Language")
    ax.set_ylabel("Δ (mean d_en untranslatable − control)")
    ax.set_title("Per-Language Flattening Across Models\n"
                 "(Δ < 0: untranslatables closer to English anchor; "
                 "Δ > 0: untranslatables farther)",
                 fontsize=12)
    ax.legend(fontsize=9)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "compare_flattening.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ── Figure 3: normalized-depth overlay ───────────────────────────────────────

def make_patch_depth_normalized():
    available = [(k, v) for k, v in MODELS.items()
                 if load_patch(v["name"]) is not None]
    if not available:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    for key, meta in available:
        df  = load_patch(meta["name"])
        sub = df[df["category"] == "untranslatable"]
        summary = sub.groupby("layer")["patch_effect"].mean().reset_index()
        summary["depth_frac"] = (summary["layer"] - 1) / (meta["layers"] - 1)
        ax.plot(summary["depth_frac"], summary["patch_effect"],
                color=meta["color"], label=meta["label"], linewidth=2,
                marker="o", markersize=4)

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Relative Depth (fraction of model layers)")
    ax.set_ylabel("Mean Patch Effect (untranslatables only)")
    ax.set_title("English Routing Depth Profile — Untranslatables\n"
                 "(x-axis normalized to model depth)", fontsize=11)
    ax.legend()
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "compare_patch_normalized.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ── Figure 4: training-regime dissociation (new) ──────────────────────────────

def make_regime_comparison():
    """
    Key figure for the paper: Δ_L by layer, colored by training regime.
    English-dominant models (mBERT, XLM-R, Llama-3): should show Δ < 0
    Multilingual-balanced model (Aya Expanse): should show Δ > 0

    Uses normalized layer depth so all models appear on [0, 1] x-axis.
    """
    dfs = {}
    for key, meta in MODELS.items():
        df = load_d_en(meta["name"])
        if df is not None:
            dfs[key] = df

    if len(dfs) < 2:
        print("Need at least 2 models for regime comparison.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    regime_styles = {
        "english_dominant":     {"linestyle": "-",  "alpha": 0.85},
        "multilingual_balanced":{"linestyle": "--", "alpha": 1.0},
    }

    for key, df in dfs.items():
        meta    = MODELS[key]
        by_layer = compute_delta_by_layer(df)
        layers  = sorted(by_layer.keys())
        vals    = [by_layer[l] for l in layers]
        depth_frac = [(l - 1) / (meta["layers"] - 1) for l in layers]
        style   = regime_styles[meta["regime"]]
        ax.plot(depth_frac, vals,
                color=meta["color"], label=meta["label"],
                linewidth=2.5, marker="o", markersize=3,
                linestyle=style["linestyle"], alpha=style["alpha"])

    ax.axhline(0, color="black", linewidth=1.0)
    ax.fill_between([0, 1], [0, 0], [-0.15, -0.15],
                    alpha=0.04, color="steelblue",
                    label="Flattening zone (Δ < 0)")
    ax.fill_between([0, 1], [0, 0], [0.10, 0.10],
                    alpha=0.04, color="crimson",
                    label="Anti-flattening zone (Δ > 0)")
    ax.set_xlabel("Relative Layer Depth (0 = first layer, 1 = last layer)", fontsize=11)
    ax.set_ylabel("Δ_L (mean d_en untranslatable − control)", fontsize=11)
    ax.set_title("Training-Regime Dissociation: Does the Model Think in English?\n"
                 "Solid lines = English-dominant; dashed = multilingual-balanced (Aya Expanse 8B)",
                 fontsize=11)
    ax.legend(fontsize=9, loc="lower right")
    ax.set_xlim(0, 1)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "compare_regime.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("Generating cross-model comparison figures...")
    make_patch_comparison()
    make_flattening_comparison()
    make_patch_depth_normalized()
    make_regime_comparison()
    print("Done.")
