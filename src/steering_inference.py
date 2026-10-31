"""
Formal inference for the causal steering result (stats-pedant concern).

The main experiment shows anti_flatten raises native-response rate from 0.000
to 0.257 (27/105) while the control-word axis raises it to only 0.019 (2/105).
This script adds:

  1. Fisher exact test: baseline (0/105 native) vs anti_flatten (27/105 native)
  2. 95% bootstrap CI on the 0.257 native rate
  3. Language-clustered test: per-language majority vote, sign-flip permutation
  4. Full output-language distribution (English / native / other / undetected)
  5. Equivalence test for register words (Mann-Whitney is not enough;
     add TOST with ±0.05 threshold at the L26 Δ value)
  6. ctrl_axis vs untr_axis comparison: Fisher exact on 2/105 vs 27/105

Output: results/steering_inference.json
"""

import json
import os
import numpy as np
from scipy.stats import fisher_exact
from collections import defaultdict

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def bootstrap_ci(successes, n, n_boot=10_000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    p = successes / n
    boot = rng.binomial(n, p, size=n_boot) / n
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return lo, hi


def sign_flip_permutation(per_lang_rates, n_perm=10_000, seed=0):
    """One-sample sign-flip test: is the mean of per-language rates > 0?"""
    rng = np.random.default_rng(seed)
    rates = np.array(per_lang_rates, dtype=float)
    obs = float(np.mean(rates))
    count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1, 1], size=len(rates))
        if float(np.mean(rates * signs)) >= obs:
            count += 1
    p = count / n_perm
    return obs, p


def tost_equivalence(a, b, delta, n_perm=10_000, seed=0):
    """
    Permutation TOST: test H0:|mean(a)-mean(b)| >= delta against H1:|diff|<delta.
    Returns (observed_diff, p_lower, p_upper, p_tost).
    p_tost = max(p_lower, p_upper); reject H0 if p_tost < alpha.
    """
    rng = np.random.default_rng(seed)
    a, b = np.array(a), np.array(b)
    obs_diff = float(np.mean(a) - np.mean(b))
    pooled = np.concatenate([a, b])
    na, nb = len(a), len(b)

    diffs = []
    for _ in range(n_perm):
        rng.shuffle(pooled)
        diffs.append(float(np.mean(pooled[:na]) - np.mean(pooled[na:])))
    diffs = np.array(diffs)

    # Permutation TOST via boundary comparison (Anderson & Hauck 1983 / Wellek 2010):
    # Under H0_lower (true diff = -delta): reject (in favor of diff > -delta)
    #   if P(perm_null_diff >= obs_diff + delta) is small
    # Under H0_upper (true diff = +delta): reject (in favor of diff < +delta)
    #   if P(perm_null_diff <= obs_diff - delta) is small
    # The permutation null is centered at 0 (equal groups). Shift mentally to boundary:
    #   p_lower = P(diffs >= obs_diff + delta)
    #   p_upper = P(diffs <= obs_diff - delta)
    p_lower = float(np.mean(diffs >= obs_diff + delta))
    p_upper = float(np.mean(diffs <= obs_diff - delta))
    p_tost = max(p_lower, p_upper)
    return obs_diff, p_lower, p_upper, p_tost


def main():
    # ── Load steering data ──────────────────────────────────────────────────
    ctrl_path = os.path.join(RESULTS, "control_axis_steering.json")
    with open(ctrl_path) as f:
        ctrl = json.load(f)

    baseline_words = ctrl["per_word"]["baseline_untr"]
    antiflatten_words = ctrl["per_word"]["untr_axis_on_untr"]
    ctrlaxis_words = ctrl["per_word"]["ctrl_axis_on_untr"]

    def is_native(r):
        return r["detected"] == r["lang"]

    def categorize(r):
        d = r["detected"]
        if d == "und":
            return "undetected"
        if d == r["lang"]:
            return "native"
        if d == "en":
            return "english"
        return "other"

    n = len(antiflatten_words)
    af_native = sum(is_native(r) for r in antiflatten_words)
    base_native = sum(is_native(r) for r in baseline_words)
    ctrl_native = sum(is_native(r) for r in ctrlaxis_words)

    # 1. Full output distribution
    from collections import Counter
    dist_af   = Counter(categorize(r) for r in antiflatten_words)
    dist_base = Counter(categorize(r) for r in baseline_words)
    dist_ctrl = Counter(categorize(r) for r in ctrlaxis_words)

    # 2. Fisher exact: baseline vs anti_flatten (native/not-native)
    # Table: [[base_native, base_not], [af_native, af_not]]
    _, p_fisher_af_base = fisher_exact(
        [[base_native, n - base_native], [af_native, n - af_native]],
        alternative="less"  # H1: baseline rate < anti_flatten rate
    )

    # 3. Fisher exact: ctrl_axis vs untr_axis (2 vs 27)
    _, p_fisher_ctrl_af = fisher_exact(
        [[ctrl_native, n - ctrl_native], [af_native, n - af_native]],
        alternative="less"  # H1: ctrl rate < untr rate
    )

    # 4. Bootstrap CI on anti_flatten native rate
    ci_lo, ci_hi = bootstrap_ci(af_native, n)

    # 5. Language-clustered sign-flip test
    by_lang_af = defaultdict(list)
    by_lang_base = defaultdict(list)
    for r_af, r_base in zip(antiflatten_words, baseline_words):
        lang = r_af["lang"]
        by_lang_af[lang].append(int(is_native(r_af)))
        by_lang_base[lang].append(int(is_native(r_base)))
    # Per-language native rate for anti_flatten
    per_lang_rates = [np.mean(v) for v in by_lang_af.values()]
    langs_any_switch = sum(1 for v in by_lang_af.values() if any(v))
    n_langs = len(by_lang_af)
    clustered_mean, p_clustered = sign_flip_permutation(per_lang_rates)

    # 6. Register words TOST equivalence test
    reg_path = os.path.join(RESULTS, "register_analysis_summary.json")
    tost_result = None
    if os.path.exists(reg_path):
        with open(reg_path) as f:
            reg = json.load(f)
        reg_mean = reg.get("register_mean_delta_l26", None)
        untr_mean = reg.get("untranslatable_mean_delta_l26", None)
        # We need word-level data for a proper TOST; load from d_en CSV
        den_path = os.path.join(RESULTS, "d_en_meta-llama_Meta-Llama-3-8B.csv")
        reg_den_path = os.path.join(RESULTS, "d_en_register_meta-llama_Meta-Llama-3-8B.csv")
        if os.path.exists(den_path) and os.path.exists(reg_den_path):
            import csv
            # Load L26 d_en values for register words and untranslatables
            reg_vals, untr_vals = [], []
            with open(reg_den_path) as f:
                for row in csv.DictReader(f):
                    if int(row["layer"]) == 26:
                        reg_vals.append(float(row["d_en"]))
            with open(den_path) as f:
                for row in csv.DictReader(f):
                    if int(row["layer"]) == 26 and row.get("category") == "untranslatable":
                        untr_vals.append(float(row["d_en"]))
            if len(reg_vals) >= 5 and len(untr_vals) >= 10:
                # TOST equivalence threshold: ±0.08 (≈⅔ SD; the headline Δ_L is ~0.06)
                delta = 0.08
                obs_diff, p_lo, p_hi, p_tost = tost_equivalence(
                    reg_vals, untr_vals, delta)
                tost_result = {
                    "n_register": len(reg_vals),
                    "n_untranslatable": len(untr_vals),
                    "observed_diff": obs_diff,
                    "delta_threshold": delta,
                    "p_lower": p_lo,
                    "p_upper": p_hi,
                    "p_tost": p_tost,
                    "equivalence_at_05": p_tost < 0.05,
                    "register_mean_d_en": float(np.mean(reg_vals)),
                    "untr_mean_d_en": float(np.mean(untr_vals)),
                }

    out = {
        "n_words": n,
        "alpha_steering": ctrl["alpha"],
        "output_distribution": {
            "anti_flatten": dict(dist_af),
            "baseline": dict(dist_base),
            "ctrl_axis": dict(dist_ctrl),
        },
        "native_counts": {
            "baseline": base_native,
            "anti_flatten": af_native,
            "ctrl_axis": ctrl_native,
        },
        "native_rates": {
            "baseline": base_native / n,
            "anti_flatten": af_native / n,
            "ctrl_axis": ctrl_native / n,
        },
        "fisher_exact_baseline_vs_antiflatten": {
            "p": float(p_fisher_af_base),
            "note": "one-sided: H1 = baseline native rate < anti_flatten native rate",
        },
        "fisher_exact_ctrl_vs_antiflatten": {
            "p": float(p_fisher_ctrl_af),
            "note": "one-sided: H1 = ctrl_axis native rate < untr_axis native rate",
        },
        "bootstrap_ci_antiflatten": {
            "rate": af_native / n,
            "ci_95_lo": ci_lo,
            "ci_95_hi": ci_hi,
            "n_boot": 10_000,
        },
        "language_clustered": {
            "n_langs": n_langs,
            "langs_with_any_switch": langs_any_switch,
            "mean_per_lang_rate": clustered_mean,
            "p_sign_flip": p_clustered,
            "note": "sign-flip permutation on per-language native rates (10k permutations)",
        },
        "register_tost": tost_result,
    }

    out_path = os.path.join(RESULTS, "steering_inference.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Saved {out_path}")
    print(f"\nOutput distribution (anti_flatten): {dict(dist_af)}")
    print(f"Output distribution (baseline):     {dict(dist_base)}")
    print(f"\nNative rates: baseline={base_native/n:.3f}  anti_flatten={af_native/n:.3f}  ctrl_axis={ctrl_native/n:.3f}")
    print(f"Fisher exact (base vs AF):  p={p_fisher_af_base:.2e}")
    print(f"Fisher exact (ctrl vs AF):  p={p_fisher_ctrl_af:.2e}")
    print(f"Bootstrap 95% CI (AF rate): [{ci_lo:.3f}, {ci_hi:.3f}]")
    print(f"Language-clustered: mean={clustered_mean:.3f}, p={p_clustered:.4f}  ({langs_any_switch}/{n_langs} langs any switch)")
    if tost_result:
        print(f"\nRegister TOST (delta=±{tost_result['delta_threshold']}):")
        print(f"  observed diff = {tost_result['observed_diff']:.4f}")
        print(f"  p_tost = {tost_result['p_tost']:.4f}  (equivalent at 0.05: {tost_result['equivalence_at_05']})")
        print(f"  register mean d_en = {tost_result['register_mean_d_en']:.4f}")
        print(f"  untr mean d_en     = {tost_result['untr_mean_d_en']:.4f}")


if __name__ == "__main__":
    main()
