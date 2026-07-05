"""
Statistical significance testing for d_en results.

For each model and each layer:
  - Bootstrap 95% CI on Δ_L (resample over word pairs, 10 000 iterations)
  - Paired permutation test: H0: Δ_L = 0 (shuffle untranslatable/control labels
    within matched word pairs, 10 000 permutations)
  - Cohen's d effect size
  - Mixed-effects model: d_en ~ category + (1 | word_pair), per layer
    (word_pair = index of the matched untranslatable/control pair)

Outputs:
  results/stats_{safe}.csv   — layer-level summary (Δ, CI_lo, CI_hi, p, d)
  results/stats_{safe}.png   — Δ by layer with 95% CI bands, significance markers

Usage:
    python src/stats.py [--model mbert|xlmr|both] [--n-boot 10000] [--n-perm 10000]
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
    import statsmodels.formula.api as smf
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    print("WARNING: statsmodels not installed — mixed-effects models will be skipped.")

RESULTS_DIR = "results"
MODEL_SAFE_NAMES = {
    "mbert":   "bert-base-multilingual-cased",
    "xlmr":    "xlm-roberta-large",
    "llama3":  "meta-llama/Meta-Llama-3-8B",
    "aya":     "CohereForAI/aya-expanse-8b",
    "llama31": "meta-llama/Llama-3.1-8B",
    "mistral": "mistralai/Mistral-7B-v0.1",
    "gemma":   "google/gemma-7b",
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


def build_pair_table(rows: list[dict], layer: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Return parallel arrays (unt_vals, ctrl_vals) for matched word-language pairs at
    a given layer. Matching is by lang: for each language, we pair each untranslatable
    with each control in that language (all combinations). This gives the per-word-pair
    design needed for bootstrap/permutation.

    Returns:
        unt_vals  — (n_pairs,) d_en values for untranslatables
        ctrl_vals — (n_pairs,) d_en values for controls
        pair_ids  — (n_pairs,) string identifiers "word(lang)"
    """
    # Collect per-language lists
    unt_by_lang: dict[str, list[tuple[str, float]]] = defaultdict(list)
    ctrl_by_lang: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for r in rows:
        if r["layer"] != layer:
            continue
        if r["category"] == "untranslatable":
            unt_by_lang[r["lang"]].append((r["word"], r["d_en"]))
        elif r["category"] == "control":
            ctrl_by_lang[r["lang"]].append((r["word"], r["d_en"]))

    unt_vals, ctrl_vals, pair_ids = [], [], []
    for lang in sorted(unt_by_lang):
        if lang not in ctrl_by_lang:
            continue
        for uw, uv in unt_by_lang[lang]:
            for cw, cv in ctrl_by_lang[lang]:
                unt_vals.append(uv)
                ctrl_vals.append(cv)
                pair_ids.append(f"{uw}/{cw}({lang})")

    return np.array(unt_vals), np.array(ctrl_vals), pair_ids


# ── Statistical tests ─────────────────────────────────────────────────────────

def bootstrap_delta_ci(unt: np.ndarray, ctrl: np.ndarray,
                        n_boot: int = 10_000, alpha: float = 0.05,
                        rng: np.random.Generator | None = None) -> tuple[float, float, float]:
    """
    Bootstrap 95% CI for Δ = mean(unt) − mean(ctrl) by resampling pairs.
    Returns (delta_obs, ci_lo, ci_hi).
    """
    if rng is None:
        rng = np.random.default_rng(42)
    n = len(unt)
    delta_obs = float(np.mean(unt) - np.mean(ctrl))
    boot_deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_deltas[i] = np.mean(unt[idx]) - np.mean(ctrl[idx])
    ci_lo = float(np.percentile(boot_deltas, 100 * alpha / 2))
    ci_hi = float(np.percentile(boot_deltas, 100 * (1 - alpha / 2)))
    return delta_obs, ci_lo, ci_hi


def permutation_test(unt: np.ndarray, ctrl: np.ndarray,
                     n_perm: int = 10_000,
                     rng: np.random.Generator | None = None) -> float:
    """
    Paired permutation test: H0: mean(unt) − mean(ctrl) = 0.
    Shuffle the untranslatable/control label within each pair.
    Returns two-tailed p-value.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    n = len(unt)
    delta_obs = float(np.mean(unt) - np.mean(ctrl))
    diffs = unt - ctrl  # per-pair differences
    count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1, 1], size=n)
        perm_delta = float(np.mean(signs * diffs))
        if abs(perm_delta) >= abs(delta_obs):
            count += 1
    return count / n_perm


def cohens_d(unt: np.ndarray, ctrl: np.ndarray) -> float:
    """Pooled-SD Cohen's d for two independent groups."""
    n1, n2 = len(unt), len(ctrl)
    pooled_var = ((n1 - 1) * np.var(unt, ddof=1) + (n2 - 1) * np.var(ctrl, ddof=1)) / (n1 + n2 - 2)
    pooled_sd = np.sqrt(pooled_var + 1e-12)
    return float((np.mean(unt) - np.mean(ctrl)) / pooled_sd)


def mixed_effects_layer(rows: list[dict], layer: int) -> dict | None:
    """
    Fit: d_en ~ category + (1 | word), where category is binary (unt=1, ctrl=0).
    Returns dict with fixed-effect estimate and p-value for category, or None on failure.
    """
    if not HAS_STATSMODELS:
        return None
    import pandas as pd
    subset = [r for r in rows
              if r["layer"] == layer and r["category"] in ("untranslatable", "control")]
    if len(subset) < 10:
        return None
    df = pd.DataFrame({
        "d_en":     [r["d_en"] for r in subset],
        "category": [1 if r["category"] == "untranslatable" else 0 for r in subset],
        "word":     [r["word"] for r in subset],
    })
    try:
        model = smf.mixedlm("d_en ~ category", df, groups=df["word"])
        result = model.fit(reml=True, disp=False)
        coef = float(result.params.get("category", float("nan")))
        pval = float(result.pvalues.get("category", float("nan")))
        return {"coef": coef, "pval": pval}
    except Exception:
        return None


# ── Main analysis ─────────────────────────────────────────────────────────────

def run_stats(model_key: str, n_boot: int, n_perm: int) -> list[dict]:
    rows = load_d_en(model_key)
    num_layers = max(r["layer"] for r in rows)
    rng = np.random.default_rng(42)

    print(f"\n{'='*65}")
    print(f"MODEL: {MODEL_SAFE_NAMES[model_key]}")
    print(f"Loaded {len(rows)} d_en rows; {num_layers} layers")
    print(f"Bootstrap iterations: {n_boot}   Permutation iterations: {n_perm}")
    print(f"{'='*65}")

    header = (f"  {'L':>3s}  {'n_pairs':>7s}  {'Δ':>8s}  "
              f"{'CI_lo':>7s}  {'CI_hi':>7s}  {'p_perm':>7s}  "
              f"{'d':>6s}  {'lme_coef':>9s}  {'lme_p':>7s}")
    print(header)
    print("  " + "-" * (len(header) - 2))

    stat_rows = []
    for layer in range(1, num_layers + 1):
        unt, ctrl, pair_ids = build_pair_table(rows, layer)
        if len(unt) < 4:
            continue

        delta, ci_lo, ci_hi = bootstrap_delta_ci(unt, ctrl, n_boot=n_boot, rng=rng)
        p = permutation_test(unt, ctrl, n_perm=n_perm, rng=rng)
        d = cohens_d(unt, ctrl)
        lme = mixed_effects_layer(rows, layer)

        sig = ("***" if p < 0.001 else
               "**"  if p < 0.01  else
               "*"   if p < 0.05  else
               "ns")

        lme_coef = lme["coef"] if lme else float("nan")
        lme_pval = lme["pval"] if lme else float("nan")

        print(f"  L{layer:02d}  {len(unt):>7d}  {delta:>+8.4f}  "
              f"{ci_lo:>7.4f}  {ci_hi:>7.4f}  {p:>7.4f}{sig:>3s}  "
              f"{d:>+6.3f}  {lme_coef:>+9.4f}  {lme_pval:>7.4f}")

        stat_rows.append({
            "model":    MODEL_SAFE_NAMES[model_key],
            "layer":    layer,
            "n_pairs":  len(unt),
            "delta":    round(delta, 6),
            "ci_lo":    round(ci_lo, 6),
            "ci_hi":    round(ci_hi, 6),
            "p_perm":   round(p, 6),
            "cohens_d": round(d, 6),
            "lme_coef": round(lme_coef, 6) if not np.isnan(lme_coef) else "",
            "lme_pval": round(lme_pval, 6) if not np.isnan(lme_pval) else "",
        })

    return stat_rows


def save_csv(model_key: str, stat_rows: list[dict]):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    path = os.path.join(RESULTS_DIR, f"stats_{safe}.csv")
    if not stat_rows:
        return
    fieldnames = ["model", "layer", "n_pairs", "delta", "ci_lo", "ci_hi",
                  "p_perm", "cohens_d", "lme_coef", "lme_pval"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(stat_rows)
    print(f"\nStats saved to {path}")


def save_plot(model_key: str, stat_rows: list[dict]):
    if not stat_rows:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)

    layers  = [r["layer"]    for r in stat_rows]
    deltas  = [r["delta"]    for r in stat_rows]
    ci_lo   = [r["ci_lo"]    for r in stat_rows]
    ci_hi   = [r["ci_hi"]    for r in stat_rows]
    p_vals  = [r["p_perm"]   for r in stat_rows]
    ds      = [r["cohens_d"] for r in stat_rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    model_name = MODEL_SAFE_NAMES[model_key]

    # ── Top: Δ with CI band ───────────────────────────────────────────────
    ax1.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax1.fill_between(layers, ci_lo, ci_hi, alpha=0.25, color="crimson",
                     label="95% bootstrap CI")
    ax1.plot(layers, deltas, color="crimson", linewidth=2, marker="o",
             markersize=5, label="Δ (unt − ctrl)")

    # Significance markers above/below zero line
    for l, d_val, p in zip(layers, deltas, p_vals):
        if p < 0.05:
            sym = "***" if p < 0.001 else "**" if p < 0.01 else "*"
            offset = 0.003 if d_val >= 0 else -0.006
            ax1.text(l, d_val + offset, sym, ha="center", va="bottom",
                     fontsize=9, color="crimson")

    ax1.set_ylabel("Δ$_L$  (mean d_en: unt − ctrl)", fontsize=11)
    ax1.set_title(
        f"Statistical significance of semantic flattening — {model_name}\n"
        f"Δ < 0 = untranslatables closer to English anchor than controls",
        fontsize=11
    )
    ax1.legend(fontsize=10)
    ax1.tick_params(labelsize=9)
    ax1.set_xticks(layers)
    ax1.set_xticklabels([])

    # ── Bottom: Cohen's d ─────────────────────────────────────────────────
    bar_colors = ["steelblue" if v <= -0.2 else "lightsteelblue" for v in ds]
    ax2.bar(layers, ds, color=bar_colors, edgecolor="none", width=0.7)
    ax2.axhline(0,    color="black",  linewidth=0.8, linestyle="--")
    ax2.axhline(-0.2, color="gray",   linewidth=0.6, linestyle=":",
                label="small effect (|d|=0.2)")
    ax2.axhline(-0.5, color="gray",   linewidth=0.6, linestyle="-.",
                label="medium effect (|d|=0.5)")
    ax2.set_xlabel("Layer", fontsize=11)
    ax2.set_ylabel("Cohen's d", fontsize=11)
    ax2.set_title("Effect size by layer", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.tick_params(labelsize=9)
    ax2.set_xticks(layers)

    fig.tight_layout()
    safe = model_name.replace("/", "_")
    out_path = os.path.join(RESULTS_DIR, f"stats_{safe}.png")
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    print(f"Plot saved to {out_path}")
    plt.close(fig)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Statistical significance for d_en results.")
    parser.add_argument("--model",
                        choices=["mbert", "xlmr", "llama3", "aya", "llama31",
                                 "mistral", "gemma", "both", "all"],
                        default="both")
    parser.add_argument("--n-boot", type=int, default=10_000,
                        help="Bootstrap iterations (default: 10000)")
    parser.add_argument("--n-perm", type=int, default=10_000,
                        help="Permutation iterations (default: 10000)")
    args = parser.parse_args()

    models = (["mbert", "xlmr"] if args.model == "both" else
              ["mbert", "xlmr", "llama3", "aya", "llama31", "mistral", "gemma"]
              if args.model == "all" else [args.model])
    for model_key in models:
        stat_rows = run_stats(model_key, args.n_boot, args.n_perm)
        save_csv(model_key, stat_rows)
        save_plot(model_key, stat_rows)

    print("\nStats complete.")


if __name__ == "__main__":
    main()
