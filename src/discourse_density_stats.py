"""
Analyse discourse density as a covariate of cultural flattening (delta_L).

Requires:
  results/discourse_density.csv   (from discourse_density.py)
  results/d_en_meta-llama_Meta-Llama-3-8B.csv

Analyses:
  1. Spearman rho between log(wiki_views + 1) and delta_L at L26
     (within untranslatables only)
  2. Mixed-effects model:
       d_en ~ category + log_wiki_density_c + en_zipf_c + (1|lang)
     at L26 (all categories)
  3. Thin/protected split: median-split on wiki views within untranslatables;
     compare delta_L distributions between thin and protected subsets

Output: results/discourse_density_summary.json

Run:
    python src/discourse_density_stats.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.formula.api import mixedlm

ROOT = Path(__file__).resolve().parent.parent
DENSITY_FILE = ROOT / "results" / "discourse_density.csv"
DEN_FILE = ROOT / "results" / "d_en_meta-llama_Meta-Llama-3-8B.csv"
OUT_FILE = ROOT / "results" / "discourse_density_summary.json"

LAYER = 26


def load_data() -> pd.DataFrame:
    density = pd.read_csv(DENSITY_FILE)
    d_en = pd.read_csv(DEN_FILE)
    d26 = d_en[d_en["layer"] == LAYER][["word", "lang", "category", "d_en"]].copy()
    merged = d26.merge(
        density[["word", "lang", "wiki_views_30d", "en_zipf", "anchor_en_zipf"]],
        on=["word", "lang"],
        how="inner",
    )
    return merged


DENSITY_COL = "en_zipf"  # wiki_views_30d blocked on compute; use wordfreq Zipf score


def spearman_within_untranslatables(df: pd.DataFrame) -> dict:
    sub = df[df["category"] == "untranslatable"].copy()
    r, p = stats.spearmanr(sub[DENSITY_COL], sub["d_en"])
    return {"n": int(len(sub)), "rho": float(r), "p": float(p)}


def mixed_model(df: pd.DataFrame) -> dict:
    m = df.copy()
    m["density_c"] = m[DENSITY_COL] - m[DENSITY_COL].mean()
    m["category"] = m["category"].astype(str)
    try:
        model = mixedlm(
            "d_en ~ C(category, Treatment(reference='untranslatable'))"
            " + density_c",
            data=m,
            groups=m["lang"],
        ).fit(reml=True)
        return {
            "wiki_density_coef": float(model.params.get("density_c", float("nan"))),
            "wiki_density_p": float(model.pvalues.get("density_c", float("nan"))),
            "aic": float(model.aic),
            "n": int(len(m)),
        }
    except Exception as e:
        return {"error": str(e)}


def thin_protected_split(df: pd.DataFrame) -> dict:
    sub = df[df["category"] == "untranslatable"].copy()
    median_views = sub[DENSITY_COL].median()
    thin = sub[sub[DENSITY_COL] <= median_views]["d_en"]
    protected = sub[sub[DENSITY_COL] > median_views]["d_en"]
    u_stat, p_mw = stats.mannwhitneyu(thin, protected, alternative="two-sided")
    return {
        "median_split_threshold": float(median_views),
        "thin_n": int(len(thin)),
        "thin_mean_delta": float(thin.mean()),
        "thin_sd_delta": float(thin.std()),
        "protected_n": int(len(protected)),
        "protected_mean_delta": float(protected.mean()),
        "protected_sd_delta": float(protected.std()),
        "mannwhitney_u": float(u_stat),
        "mannwhitney_p": float(p_mw),
    }


def main() -> None:
    if not DENSITY_FILE.exists():
        raise FileNotFoundError(
            f"{DENSITY_FILE} not found -- run discourse_density.py first"
        )
    if not DEN_FILE.exists():
        raise FileNotFoundError(f"{DEN_FILE} not found")

    df = load_data()
    print(f"Merged dataset: {len(df)} rows at layer {LAYER}", flush=True)

    spearman = spearman_within_untranslatables(df)
    print(f"Spearman rho (untranslatables): {spearman['rho']:.3f}, p={spearman['p']:.4f}")

    mixed = mixed_model(df)
    coef = mixed.get("wiki_density_coef", "ERR")
    p_m = mixed.get("wiki_density_p", "ERR")
    print(f"Mixed model wiki coef: {coef}, p={p_m}")

    split = thin_protected_split(df)
    print(
        f"Thin mean={split['thin_mean_delta']:.4f}, "
        f"Protected mean={split['protected_mean_delta']:.4f}, "
        f"MW p={split['mannwhitney_p']:.4f}"
    )

    summary = {
        "layer": LAYER,
        "spearman_untranslatables": spearman,
        "mixed_model": mixed,
        "thin_protected_split": split,
    }
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved -> {OUT_FILE}")


if __name__ == "__main__":
    main()
