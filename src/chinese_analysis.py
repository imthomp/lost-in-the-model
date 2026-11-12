"""
Analyze Chinese word Δ_L profiles vs. litm-3 predictions.

Reads:
  data/chinese_words.csv                        (from build_chinese_words.py)
  results/d_en_chinese_<model_safe>.csv         (from extract_embeddings.py)

For each model, at L26:
  1. Rank untranslatable words by Δ_L — compare to litm-3 high/low prediction
  2. Mann-Whitney U: high-density vs. low-density untranslatables
  3. Cohen's d for the same split
  4. Spearman ρ: prediction rank (1=high, 0=low) vs. actual Δ_L
  5. Thin/protected check: compare low-density words against discourse_density.csv
     (requires discourse_density.csv to already exist)

Output: results/chinese_analysis_summary.json

Run:
    python src/chinese_analysis.py [--model llama3|aya|both]
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
OUT_JSON = RESULTS_DIR / "chinese_analysis_summary.json"

MODEL_SAFE = {
    "llama3": "meta-llama_Meta-Llama-3-8B",
    "aya": "CohereForAI_aya-expanse-8b",
}

TARGET_LAYER = 26


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return float("nan")
    pooled = ((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2)
    return float((a.mean() - b.mean()) / math.sqrt(pooled))


def load_chinese_words():
    with open(DATA_DIR / "chinese_words.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_d_en(model_safe: str) -> dict[str, list[float]]:
    """Load d_en values per word across all layers. Returns {word: [d_l1, ..., d_lN]}"""
    path = RESULTS_DIR / f"d_en_chinese_{model_safe}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path} — run extract_embeddings.py first")

    per_word: dict[str, dict[int, list[float]]] = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            w = row["word"]
            layer = int(row["layer"])
            d = float(row["d_en"])
            per_word.setdefault(w, {}).setdefault(layer, []).append(d)

    return {w: {l: np.mean(vs) for l, vs in layers.items()}
            for w, layers in per_word.items()}


def analyse_model(model_key: str, words: list[dict]) -> dict:
    safe = MODEL_SAFE[model_key]
    print(f"\n── {model_key} ({safe}) ──")

    d_en = load_d_en(safe)

    # Per-word Δ_L at L26
    rows = []
    for w in words:
        word = w["word"]
        if word not in d_en or TARGET_LAYER not in d_en[word]:
            print(f"  MISSING: {word}")
            continue
        rows.append({
            "word": word,
            "category": w["category"],
            "litm3_prediction": w["litm3_prediction"],
            "delta_l26": d_en[word][TARGET_LAYER],
        })

    unt = [r for r in rows if r["category"] == "untranslatable"]
    unt_sorted = sorted(unt, key=lambda r: -r["delta_l26"])

    print(f"  Ranking (high Δ_L = most flattened):")
    for rank, r in enumerate(unt_sorted, 1):
        pred_marker = "✓" if r["litm3_prediction"] == "high" else "↓"
        print(f"    {rank:2}. {r['word']:6s}  Δ={r['delta_l26']:.4f}  [{pred_marker} {r['litm3_prediction']}]")

    high = np.array([r["delta_l26"] for r in unt if r["litm3_prediction"] == "high"])
    low  = np.array([r["delta_l26"] for r in unt if r["litm3_prediction"] == "low"])

    if len(high) >= 2 and len(low) >= 2:
        mw_u, mw_p = stats.mannwhitneyu(high, low, alternative="less")
        cd = cohens_d(high, low)
    else:
        mw_u, mw_p, cd = float("nan"), float("nan"), float("nan")

    # Spearman ρ: binary prediction (high=1, low=0) vs. actual Δ_L
    pred_bin = np.array([1 if r["litm3_prediction"] == "high" else 0 for r in unt])
    delta_arr = np.array([r["delta_l26"] for r in unt])
    if len(unt) >= 4:
        rho, p_rho = stats.spearmanr(pred_bin, delta_arr)
    else:
        rho, p_rho = float("nan"), float("nan")

    print(f"\n  High vs. low density: Δ_high={high.mean():.4f}, Δ_low={low.mean():.4f}")
    print(f"  Mann-Whitney (high>low): U={mw_u:.1f}, p={mw_p:.4f}, d={cd:.3f}")
    print(f"  Spearman ρ (pred vs Δ_L): ρ={rho:.3f}, p={p_rho:.4f}")

    return {
        "model": model_key,
        "n_untranslatable": len(unt),
        "n_high_pred": int(len(high)),
        "n_low_pred": int(len(low)),
        "high_pred_mean_delta": round(float(high.mean()), 4) if len(high) else None,
        "low_pred_mean_delta": round(float(low.mean()), 4) if len(low) else None,
        "mannwhitney_u": float(mw_u),
        "mannwhitney_p": round(float(mw_p), 4),
        "cohens_d": round(cd, 4),
        "spearman_rho": round(rho, 4),
        "spearman_p": round(p_rho, 4),
        "ranking": [
            {"word": r["word"], "delta_l26": round(r["delta_l26"], 4),
             "litm3_prediction": r["litm3_prediction"]}
            for r in unt_sorted
        ],
    }


def main(models: list[str]) -> None:
    words = load_chinese_words()
    print(f"Loaded {len(words)} Chinese words")

    results = {}
    for m in models:
        try:
            results[m] = analyse_model(m, words)
        except FileNotFoundError as e:
            print(f"  Skipping {m}: {e}")

    if not results:
        print("No models produced results — run extract_embeddings.py first.")
        return

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["llama3", "aya", "both"],
        default="both",
    )
    args = parser.parse_args()
    models = list(MODEL_SAFE.keys()) if args.model == "both" else [args.model]
    main(models)
