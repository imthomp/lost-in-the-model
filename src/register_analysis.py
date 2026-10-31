"""
Extract layer-by-layer Δ_L for register-marking words and analyse the profile.

Tests litm-1 run2 prediction: if cultural flattening is special, register words
should show a FLAT Δ_L profile (no systematic pull toward English anchor),
whereas untranslatable words show the known bipartite U-shape.

Reads:
  data/register_words.csv     (from build_register_controls.py)
  data/register_sentences.csv

For embedding extraction, reuses run_extraction() from extract_embeddings.py.
Output CSVs use a "register_" prefix to avoid colliding with main pipeline files:
  results/d_en_register_<safe>.csv
  results/embeddings_register_<safe>.npz

Then loads the main untranslatable d_en CSV for the same model and runs:
  1. Per-layer mean Δ_L for register vs. untranslatable categories
  2. Mann-Whitney U at L26: register vs. untranslatable
  3. Profile flatness test: Friedman test on per-layer register Δ_L values
     (flat profile = non-significant Friedman)
  4. Saves results/register_analysis_summary.json

Run:
    python src/register_analysis.py --model llama3 [--extract-only] [--analyse-only]
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
SRC_DIR = ROOT / "src"

sys.path.insert(0, str(ROOT))
from src.extract_embeddings import (
    MODEL_CONFIGS,
    load_sentences,
    run_extraction,
)

TARGET_LAYER = 26


def load_register_words():
    path = DATA_DIR / "register_words.csv"
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # extract_embeddings expects a "mbert_ok" column; add it so the function works
    for r in rows:
        r.setdefault("mbert_ok", "0")
    return rows


def load_register_sentences():
    return load_sentences(str(DATA_DIR / "register_sentences.csv"))


def build_anchor_sentences(words: list[dict]) -> dict[str, str]:
    """Minimal anchor sentences: '<anchor>' used directly as context."""
    return {w["anchor"]: w["anchor"] for w in words}


def save_register_results(model_key: str, d_en_rows: list[dict], raw_embs: dict):
    cfg = MODEL_CONFIGS[model_key]
    safe = cfg["name"].replace("/", "_")
    RESULTS_DIR.mkdir(exist_ok=True)

    csv_path = RESULTS_DIR / f"d_en_register_{safe}.csv"
    if d_en_rows:
        fieldnames = ["word", "lang", "anchor", "category", "model", "layer", "d_en"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(d_en_rows)
        print(f"Saved {len(d_en_rows)} rows -> {csv_path}")

    npz_path = RESULTS_DIR / f"embeddings_register_{safe}.npz"
    if raw_embs:
        np.savez_compressed(
            npz_path,
            **{f"{w}__{l}": arr for (w, l), arr in raw_embs.items()},
        )
        print(f"Saved {len(raw_embs)} embeddings -> {npz_path}")


def analyse(model_key: str):
    cfg = MODEL_CONFIGS[model_key]
    safe = cfg["name"].replace("/", "_")
    num_layers = cfg["num_layers"]

    reg_csv = RESULTS_DIR / f"d_en_register_{safe}.csv"
    unt_csv = RESULTS_DIR / f"d_en_{safe}.csv"

    if not reg_csv.exists():
        print(f"Missing {reg_csv} — run with --extract-only first")
        sys.exit(1)

    def load_d_en(path: Path, category_filter=None) -> dict[str, dict[int, list[float]]]:
        out: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if category_filter and row["category"] not in category_filter:
                    continue
                out[row["word"]][int(row["layer"])].append(float(row["d_en"]))
        return {w: {l: float(np.mean(vs)) for l, vs in layers.items()}
                for w, layers in out.items()}

    reg_d = load_d_en(reg_csv)
    unt_d = load_d_en(unt_csv, category_filter={"untranslatable"}) if unt_csv.exists() else {}

    layers = list(range(1, num_layers + 1))

    def profile(d_dict: dict) -> np.ndarray:
        """Mean Δ_L across words for each layer."""
        arr = np.full((len(d_dict), len(layers)), float("nan"))
        for i, (word, layer_vals) in enumerate(d_dict.items()):
            for j, l in enumerate(layers):
                if l in layer_vals:
                    arr[i, j] = layer_vals[l]
        return np.nanmean(arr, axis=0)

    reg_profile = profile(reg_d)
    unt_profile = profile(unt_d) if unt_d else None

    print(f"\nRegister profile at L{TARGET_LAYER}: {reg_profile[TARGET_LAYER-1]:.4f}")
    if unt_profile is not None:
        print(f"Untranslatable profile at L{TARGET_LAYER}: {unt_profile[TARGET_LAYER-1]:.4f}")

    # Friedman test on register profile (test flatness across layers)
    reg_matrix = np.array([[d_dict.get(l, float("nan")) for l in layers]
                            for d_dict in reg_d.values()])
    # Drop layers with NaN
    valid_cols = [j for j in range(len(layers)) if not np.any(np.isnan(reg_matrix[:, j]))]
    if len(valid_cols) >= 3 and len(reg_d) >= 3:
        sub = reg_matrix[:, valid_cols]
        friedman_stat, friedman_p = stats.friedmanchisquare(*sub.T)
    else:
        friedman_stat, friedman_p = float("nan"), float("nan")

    # Mann-Whitney at L26: register vs. untranslatable
    reg_l26 = np.array([d.get(TARGET_LAYER, float("nan")) for d in reg_d.values()])
    reg_l26 = reg_l26[~np.isnan(reg_l26)]
    unt_l26 = np.array([d.get(TARGET_LAYER, float("nan")) for d in unt_d.values()])
    unt_l26 = unt_l26[~np.isnan(unt_l26)]

    if len(reg_l26) >= 2 and len(unt_l26) >= 2:
        mw_u, mw_p = stats.mannwhitneyu(unt_l26, reg_l26, alternative="greater")
    else:
        mw_u, mw_p = float("nan"), float("nan")

    print(f"Friedman (register profile flat?): χ²={friedman_stat:.3f}, p={friedman_p:.4f}")
    print(f"Mann-Whitney (unt>reg at L{TARGET_LAYER}): U={mw_u:.1f}, p={mw_p:.4f}")

    summary = {
        "model": model_key,
        "target_layer": TARGET_LAYER,
        "n_register_words": len(reg_d),
        "n_untranslatable_words": len(unt_d),
        "register_mean_delta_l26": round(float(reg_l26.mean()), 4) if len(reg_l26) else None,
        "untranslatable_mean_delta_l26": round(float(unt_l26.mean()), 4) if len(unt_l26) else None,
        "friedman_stat": round(friedman_stat, 4),
        "friedman_p": round(friedman_p, 4),
        "mannwhitney_u": float(mw_u),
        "mannwhitney_p": round(float(mw_p), 4),
        "register_profile": [round(float(v), 4) for v in reg_profile],
        "untranslatable_profile": [round(float(v), 4) for v in unt_profile] if unt_profile is not None else None,
    }

    out_json = RESULTS_DIR / "register_analysis_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved -> {out_json}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_CONFIGS), default="llama3")
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()

    if not args.analyse_only:
        words = load_register_words()
        sents = load_register_sentences()
        anchor_sents = build_anchor_sentences(words)
        print(f"Loaded {len(words)} register words, {sum(len(v) for v in sents.values())} sentences")
        d_en_rows, raw_embs, _ = run_extraction(args.model, words, sents, anchor_sents)
        save_register_results(args.model, d_en_rows, raw_embs)

    if not args.extract_only:
        analyse(args.model)


if __name__ == "__main__":
    main()
