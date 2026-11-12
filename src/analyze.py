"""
Analyze d_en results after extract_embeddings.py has run.

Checks:
  1. d_en values in expected range (0.0–0.8)
  2. Δ < 0 pattern holds per language (untranslatables closer to English than controls)
  3. 4-condition gradient: english_control < untranslatable < control < random_baseline
  4. Cultural nouns: how they compare to abstract untranslatables

Usage:
    python src/analyze.py [--model mbert|xlmr] [--layer 6]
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

RESULTS_DIR = "results"
MODEL_SAFE_NAMES = {
    "mbert":   "bert-base-multilingual-cased",
    "xlmr":    "xlm-roberta-large",
    "llama3":  "meta-llama/Meta-Llama-3-8B",
}

# ── Data loading ──────────────────────────────────────────────────────────────

def load_d_en(model_key: str) -> list[dict]:
    safe_name = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    path = os.path.join(RESULTS_DIR, f"d_en_{safe_name}.csv")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Run extract_embeddings.py first.")
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["layer"] = int(r["layer"])
        r["d_en"]  = float(r["d_en"])
    return rows


# ── Analysis ──────────────────────────────────────────────────────────────────

def get_mean_d_en(rows: list[dict], category: str, layer: int,
                  lang: str | None = None) -> float | None:
    subset = [r for r in rows if r["category"] == category and r["layer"] == layer]
    if lang:
        subset = [r for r in subset if r["lang"] == lang]
    if not subset:
        return None
    return float(np.mean([r["d_en"] for r in subset]))


def section_range_check(rows: list[dict], target_layer: int):
    print("\n" + "=" * 65)
    print(f"SECTION 1: d_en range check at layer {target_layer}")
    print("=" * 65)
    cats = ["english_control", "untranslatable", "control",
            "cultural_noun", "random_baseline"]
    for cat in cats:
        vals = [r["d_en"] for r in rows
                if r["category"] == cat and r["layer"] == target_layer]
        if not vals:
            print(f"  {cat:<20s}  (no data)")
            continue
        print(f"  {cat:<20s}  n={len(vals):3d}  "
              f"mean={np.mean(vals):.3f}  "
              f"min={min(vals):.3f}  "
              f"max={max(vals):.3f}")


def section_gradient(rows: list[dict], target_layer: int):
    print("\n" + "=" * 65)
    print(f"SECTION 2: 4-condition gradient at layer {target_layer}")
    print("Expected order: english_control < untranslatable < control < random_baseline")
    print("=" * 65)
    order = ["english_control", "untranslatable", "control", "random_baseline"]
    means = {}
    for cat in order:
        m = get_mean_d_en(rows, cat, target_layer)
        means[cat] = m
        arrow = ""
        if m is not None:
            print(f"  {cat:<20s}  {m:.3f}  {arrow}")
        else:
            print(f"  {cat:<20s}  (no data)")

    # Check ordering
    vals = [means[c] for c in order if means[c] is not None]
    if len(vals) >= 2:
        is_ordered = all(vals[i] <= vals[i+1] for i in range(len(vals)-1))
        status = "HOLDS" if is_ordered else "VIOLATED"
        print(f"\n  Gradient order: {status}")


def section_within_lang_delta(rows: list[dict], target_layer: int):
    print("\n" + "=" * 65)
    print(f"SECTION 3: Within-language Δ d_en at layer {target_layer}")
    print("  Δ = mean_d_en(untranslatables) − mean_d_en(controls)")
    print("  Δ < 0 → flattening (untranslatables closer to English)")
    print("=" * 65)

    langs = sorted(set(r["lang"] for r in rows
                       if r["category"] in ("untranslatable", "control")))
    neg_count = 0
    header = f"  {'lang':6s}  {'n_unt':6s}  {'n_ctrl':6s}  {'Δ':>8s}  direction"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for lang in langs:
        unt_vals  = [r["d_en"] for r in rows
                     if r["lang"] == lang and r["category"] == "untranslatable"
                     and r["layer"] == target_layer]
        ctrl_vals = [r["d_en"] for r in rows
                     if r["lang"] == lang and r["category"] == "control"
                     and r["layer"] == target_layer]
        if not unt_vals or not ctrl_vals:
            continue
        delta = np.mean(unt_vals) - np.mean(ctrl_vals)
        direction = "← flattening" if delta < 0 else "→ gap preserved"
        if delta < 0:
            neg_count += 1
        print(f"  {lang:<6s}  {len(unt_vals):6d}  {len(ctrl_vals):6d}  "
              f"{delta:+.3f}   {direction}")

    total_langs = sum(1 for l in langs
                      if any(r["lang"] == l and r["category"] == "untranslatable"
                             and r["layer"] == target_layer for r in rows)
                      and any(r["lang"] == l and r["category"] == "control"
                              and r["layer"] == target_layer for r in rows))
    print(f"\n  Languages with Δ<0 at L{target_layer}: {neg_count}/{total_langs}")
    print(f"  (Flattening hypothesis predicts: all {total_langs})")


def section_cultural_nouns(rows: list[dict], target_layer: int):
    print("\n" + "=" * 65)
    print(f"SECTION 4: Cultural nouns vs abstract untranslatables at L{target_layer}")
    print("=" * 65)
    abstract_mean = get_mean_d_en(rows, "untranslatable", target_layer)
    cultural_mean = get_mean_d_en(rows, "cultural_noun",  target_layer)
    control_mean  = get_mean_d_en(rows, "control",        target_layer)
    print(f"  control (exact translation):  {control_mean:.3f}")
    print(f"  untranslatable (abstract):    {abstract_mean:.3f}")
    print(f"  cultural_noun (food/material):{cultural_mean:.3f}")
    if abstract_mean and cultural_mean:
        diff = cultural_mean - abstract_mean
        direction = "farther" if diff > 0 else "closer"
        print(f"  Cultural nouns are {abs(diff):.3f} {direction} to English anchors "
              f"than abstract untranslatables.")

    print()
    cn_rows = [r for r in rows if r["category"] == "cultural_noun"
               and r["layer"] == target_layer]
    for r in sorted(cn_rows, key=lambda x: x["d_en"]):
        print(f"    {r['word']:15s} ({r['lang']})  d_en={r['d_en']:.3f}  "
              f"anchor={r['anchor']}")


def section_layer_profile(rows: list[dict]):
    print("\n" + "=" * 65)
    print("SECTION 5: Δ d_en by layer (summary, all languages combined)")
    print("=" * 65)
    num_layers = max(r["layer"] for r in rows)
    header = "  layer  unt_mean  ctrl_mean  Δ(unt−ctrl)  en_ctrl   random"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for layer in range(1, num_layers + 1):
        unt  = get_mean_d_en(rows, "untranslatable",  layer)
        ctrl = get_mean_d_en(rows, "control",         layer)
        en   = get_mean_d_en(rows, "english_control", layer)
        rnd  = get_mean_d_en(rows, "random_baseline", layer)
        delta = (unt - ctrl) if unt and ctrl else None
        fmt = lambda x: f"{x:.3f}" if x is not None else "  N/A "
        delta_s = f"{delta:+.3f}" if delta is not None else "  N/A "
        print(f"  L{layer:02d}    {fmt(unt)}    {fmt(ctrl)}    {delta_s}      "
              f"{fmt(en)}   {fmt(rnd)}")


def save_plot(rows: list[dict], model_key: str):
    num_layers = max(r["layer"] for r in rows)
    layers = list(range(1, num_layers + 1))

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(10, 8))
    model_name = MODEL_SAFE_NAMES[model_key]

    cats_top = {
        "english_control": ("steelblue", "English controls (boundary)"),
        "untranslatable":  ("crimson",   "Untranslatables"),
        "control":         ("forestgreen", "Same-lang controls"),
        "cultural_noun":   ("darkorange",  "Cultural nouns"),
        "random_baseline": ("gray",        "Random baseline (ceiling)"),
    }
    styles_top = {
        "english_control": "-",
        "untranslatable":  "-",
        "control":         "--",
        "cultural_noun":   "-.",
        "random_baseline": ":",
    }

    for cat, (color, label) in cats_top.items():
        means = [get_mean_d_en(rows, cat, l) for l in layers]
        if any(m is not None for m in means):
            ax_top.plot(layers, [m if m else np.nan for m in means],
                        color=color, linestyle=styles_top[cat],
                        linewidth=1.8, label=label)

    ax_top.set_ylabel("mean d_en (cosine distance to English anchor)")
    ax_top.set_title(f"d_en by layer — {model_name}", fontsize=10)
    ax_top.legend(fontsize=8, loc="upper left",
                  bbox_to_anchor=(1.01, 1), borderaxespad=0)
    ax_top.set_xticks(layers)
    ax_top.set_xticklabels([])

    # Bottom: within-language delta by layer
    lang_colors = {
        "pt": "#e6194b", "da": "#3cb44b", "de": "#4363d8",
        "cy": "#f58231", "fi": "#911eb4", "fr": "#00b4d8",
        "es": "#ff69b4", "nl": "#808000", "no": "#469990",
        "it": "#9a6324", "ru": "#800000", "ja": "#42d4f4",
        "ko": "#f032e6", "tr": "#aaffc3",
    }
    langs = sorted(set(r["lang"] for r in rows
                       if r["category"] in ("untranslatable", "control")))
    for lang in langs:
        deltas = []
        for layer in layers:
            unt  = get_mean_d_en(rows, "untranslatable", layer, lang)
            ctrl = get_mean_d_en(rows, "control",        layer, lang)
            deltas.append((unt - ctrl) if unt and ctrl else np.nan)
        ax_bot.plot(layers, deltas, color=lang_colors.get(lang, "gray"),
                    linewidth=1.5, marker="o", markersize=3, label=lang)

    ax_bot.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax_bot.text(0.98, 0.04, "← untranslatables closer to English (flattening)",
                transform=ax_bot.transAxes, ha="right", va="bottom",
                fontsize=7.5, color="steelblue", style="italic")
    ax_bot.set_xlabel("Layer")
    ax_bot.set_ylabel("Δ d_en  (untranslatable − control)")
    ax_bot.set_title("Within-language d_en delta by layer", fontsize=10)
    ax_bot.legend(fontsize=7, loc="upper left",
                  bbox_to_anchor=(1.01, 1), borderaxespad=0)
    ax_bot.set_xticks(layers)

    fig.tight_layout()
    safe_name = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    out_path = os.path.join(RESULTS_DIR, f"analysis_{safe_name}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to {out_path}")
    plt.close(fig)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Analyze d_en results.")
    parser.add_argument("--model", choices=["mbert", "xlmr", "llama3", "both", "all"],
                        default="both")
    parser.add_argument("--layer", type=int, default=6,
                        help="Primary layer for summary stats (default: 6)")
    args = parser.parse_args()

    models = (["mbert", "xlmr"] if args.model == "both" else
              ["mbert", "xlmr", "llama3"] if args.model == "all" else
              [args.model])

    for model_key in models:
        safe = MODEL_SAFE_NAMES[model_key].replace("/", "_")
        path = os.path.join(RESULTS_DIR, f"d_en_{safe}.csv")
        if not os.path.exists(path):
            print(f"Skipping {model_key}: {path} not found.")
            continue

        rows = load_d_en(model_key)
        print(f"\n{'='*65}")
        print(f"MODEL: {MODEL_SAFE_NAMES[model_key]}")
        print(f"Loaded {len(rows)} d_en rows")
        print(f"{'='*65}")

        section_range_check(rows, args.layer)
        section_gradient(rows, args.layer)
        section_within_lang_delta(rows, args.layer)
        section_cultural_nouns(rows, args.layer)
        section_layer_profile(rows)
        save_plot(rows, model_key)


if __name__ == "__main__":
    main()
