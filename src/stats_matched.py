"""
Per-language Delta_L analysis on a length+frequency-MATCHED subset (primary),
with the full set reported alongside as robustness.

Why this exists (reviewer-driven):
  * The previous primary analysis paired every untranslatable with every control
    within a language (all combinations), reusing each word in many "pairs" ->
    non-independent units and an anti-conservative permutation test. Here the
    UNIT OF ANALYSIS IS THE LANGUAGE: one Delta_L per language, then a
    one-sample test across languages (n ~ 26-28). This is the conservative,
    defensible design and matches the per-language description in the paper.
  * Anchor LENGTH (untranslatable anchors run longer) and anchor FREQUENCY
    (controls are higher-frequency) are confounds. We build a subset in which
    the two groups are balanced on both, via per-language caliper matching, and
    report it as the PRIMARY result, not a sensitivity check.

Matching (within each language, greedy, caliper):
  pair each untranslatable u with the nearest unused control c minimizing
  |len(anchor_u) - len(anchor_c)| + lambda*|zipf_u - zipf_c|, subject to
  |Δlen| <= LEN_CAL and |Δzipf| <= ZIPF_CAL. Unmatched words are dropped.

Across-language inference on per-language Delta_L:
  * mean Delta_L with a bootstrap 95% CI (resample languages)
  * sign test (how many languages have Delta_L < 0)
  * sign-flip permutation test (10k) on the mean

Runs on existing d_en_{safe}.csv + wordfreq — CPU only, no GPU.

Usage:
    python src/stats_matched.py --model llama3 --layers 1 6 26
    python src/stats_matched.py --model all --sweep
"""

import argparse
import csv
import os
import numpy as np
from collections import defaultdict

RESULTS_DIR = "results"
DATA_DIR    = "data"

MODEL_SAFE = {
    "mbert":  "bert-base-multilingual-cased",
    "xlmr":   "xlm-roberta-large",
    "llama3": "meta-llama_Meta-Llama-3-8B",
    "llama31":"meta-llama_Llama-3.1-8B",
    "aya":    "CohereForAI_aya-expanse-8b",
    "mistral":"mistralai_Mistral-7B-v0.1",
    "gemma":  "google_gemma-7b",
    "llama70":"meta-llama_Meta-Llama-3-70B",
}
DEFAULT_LAYERS = {  # layers highlighted in the paper, per model
    "mbert": [6, 11], "xlmr": [4, 18],
    "llama3": [1, 6, 26], "llama31": [1, 6, 26], "aya": [7, 30],
    "mistral": [1, 6, 26], "gemma": [1, 7, 23], "llama70": [1, 40, 64],
}

LEN_CAL  = 3      # max anchor char-length difference within a matched pair
ZIPF_CAL = 1.0    # max Zipf-frequency difference within a matched pair
LAMBDA   = 2.0    # weight on the (smaller-scale) zipf term in the match cost


def zipf(anchor):
    """English Zipf frequency of an anchor (use the first token for phrases)."""
    from wordfreq import zipf_frequency
    tok = anchor.split()[0] if anchor.split() else anchor
    try:
        return float(zipf_frequency(tok, "en"))
    except Exception:
        return 0.0


def load_rows(safe):
    path = os.path.join(RESULTS_DIR, f"d_en_{safe}.csv")
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["category"] not in ("untranslatable", "control"):
                continue
            r["layer"] = int(r["layer"]); r["d_en"] = float(r["d_en"])
            rows.append(r)
    return rows


def word_features(rows):
    """{(word,lang): {anchor,len,zipf,category}} (features are layer-independent)."""
    feats = {}
    for r in rows:
        key = (r["word"], r["lang"])
        if key not in feats:
            feats[key] = {
                "anchor":   r["anchor"],
                "len":      len(r["anchor"]),
                "zipf":     zipf(r["anchor"]),
                "category": r["category"],
                "lang":     r["lang"],
            }
    return feats


def match_subset(feats):
    """Greedy per-language caliper matching on (length, zipf). Returns set of kept (word,lang)."""
    by_lang = defaultdict(lambda: {"untranslatable": [], "control": []})
    for key, f in feats.items():
        by_lang[f["lang"]][f["category"]].append(key)

    kept = set()
    for lang, groups in by_lang.items():
        unt  = list(groups["untranslatable"])
        ctrl = list(groups["control"])
        used_ctrl = set()
        for u in unt:
            fu = feats[u]
            best, best_cost = None, None
            for c in ctrl:
                if c in used_ctrl:
                    continue
                fc = feats[c]
                dlen = abs(fu["len"] - fc["len"])
                dz   = abs(fu["zipf"] - fc["zipf"])
                if dlen > LEN_CAL or dz > ZIPF_CAL:
                    continue
                cost = dlen + LAMBDA * dz
                if best_cost is None or cost < best_cost:
                    best, best_cost = c, cost
            if best is not None:
                used_ctrl.add(best)
                kept.add(u); kept.add(best)
    return kept


def per_language_delta(rows, layer, keep=None):
    """Return {lang: Delta_L} at a layer, optionally restricted to `keep` words."""
    by_lang = defaultdict(lambda: {"untranslatable": [], "control": []})
    for r in rows:
        if r["layer"] != layer:
            continue
        key = (r["word"], r["lang"])
        if keep is not None and key not in keep:
            continue
        by_lang[r["lang"]][r["category"]].append(r["d_en"])
    out = {}
    for lang, g in by_lang.items():
        if g["untranslatable"] and g["control"]:
            out[lang] = float(np.mean(g["untranslatable"]) - np.mean(g["control"]))
    return out


def infer(deltas, n_boot=10000, n_perm=10000, seed=42):
    """One-sample inference across languages on per-language Delta_L."""
    rng = np.random.default_rng(seed)
    vals = np.array(list(deltas.values()))
    n = len(vals)
    mean = float(vals.mean())
    # bootstrap CI (resample languages)
    boot = np.array([vals[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    # sign-flip permutation on the mean
    obs = abs(mean)
    cnt = sum(abs((vals * rng.choice([-1, 1], n)).mean()) >= obs for _ in range(n_perm))
    p_perm = cnt / n_perm
    n_neg = int((vals < 0).sum())
    # cohen's d on the per-language deltas (one-sample, vs 0)
    d = mean / (vals.std(ddof=1) + 1e-12)
    return {"n_lang": n, "mean": mean, "ci_lo": ci_lo, "ci_hi": ci_hi,
            "p_perm": p_perm, "n_neg": n_neg, "cohens_d": float(d)}


def balance_report(feats, kept):
    """Mean length/zipf for each group before vs after matching + welch t-tests."""
    from scipy import stats as sc
    def grp(words, cat, field):
        return [feats[k][field] for k in words if feats[k]["category"] == cat]
    allw = set(feats)
    out = {}
    for label, words in [("full", allw), ("matched", kept)]:
        for field in ("len", "zipf"):
            u = grp(words, "untranslatable", field)
            c = grp(words, "control", field)
            t, p = sc.ttest_ind(u, c, equal_var=False) if u and c else (np.nan, np.nan)
            out[(label, field)] = (np.mean(u), np.mean(c), p, len(u), len(c))
    return out


def covariate_adjusted(rows, feats, layer):
    """
    Strictest confound control: mixed model
        d_en ~ category + length_c + zipf_c + (1 | lang)
    where length_c, zipf_c are anchor length / Zipf centered WITHIN language
    (so the covariates absorb only within-language variation, isolating the
    untranslatable-vs-control contrast from length/frequency). Returns the
    category coefficient and p-value, or None if the fit is singular/unavailable.
    Falls back to OLS with language fixed effects if the mixed fit fails.
    """
    try:
        import warnings; warnings.filterwarnings("ignore")
        import pandas as pd, statsmodels.formula.api as smf
    except Exception:
        return None
    data = [r for r in rows if r["layer"] == layer]
    if len(data) < 20:
        return None
    df = pd.DataFrame({
        "d_en":   [r["d_en"] for r in data],
        "cat":    [1 if r["category"] == "untranslatable" else 0 for r in data],
        "length": [feats[(r["word"], r["lang"])]["len"]  for r in data],
        "zipf":   [feats[(r["word"], r["lang"])]["zipf"] for r in data],
        "lang":   [r["lang"] for r in data],
    })
    df["length_c"] = df["length"] - df.groupby("lang")["length"].transform("mean")
    df["zipf_c"]   = df["zipf"]   - df.groupby("lang")["zipf"].transform("mean")
    try:
        m = smf.mixedlm("d_en ~ cat + length_c + zipf_c", df,
                        groups=df["lang"]).fit(reml=True, method="lbfgs")
        return {"beta": float(m.params["cat"]), "p": float(m.pvalues["cat"]), "via": "mixedlm"}
    except Exception:
        pass
    try:  # fallback: OLS with language fixed effects + cluster-robust SE
        import statsmodels.formula.api as smf
        m = smf.ols("d_en ~ cat + length_c + zipf_c + C(lang)", df).fit(
            cov_type="cluster", cov_kwds={"groups": df["lang"]})
        return {"beta": float(m.params["cat"]), "p": float(m.pvalues["cat"]), "via": "ols_fe"}
    except Exception:
        return None


def run(model_key, layers, sweep=False, exclude=()):
    safe = MODEL_SAFE[model_key]
    rows = [r for r in load_rows(safe) if r["lang"] not in exclude]
    feats = word_features(rows)
    kept = match_subset(feats)
    n_unt_kept = sum(1 for k in kept if feats[k]["category"] == "untranslatable")
    n_ctrl_kept = sum(1 for k in kept if feats[k]["category"] == "control")
    n_unt_full = sum(1 for f in feats.values() if f["category"] == "untranslatable")

    print(f"\n{'='*72}\nMODEL: {safe}\n{'='*72}")
    print(f"Matched subset: {n_unt_kept}/{n_unt_full} untranslatables + "
          f"{n_ctrl_kept} controls (caliper |Δlen|<={LEN_CAL}, |Δzipf|<={ZIPF_CAL})")

    bal = balance_report(feats, kept)
    print("\nGroup balance (mean untr vs ctrl, Welch p):")
    for label in ("full", "matched"):
        ln = bal[(label, "len")]; zp = bal[(label, "zipf")]
        print(f"  {label:8s}  len: {ln[0]:.2f} vs {ln[1]:.2f} (p={ln[2]:.3f})   "
              f"zipf: {zp[0]:.2f} vs {zp[1]:.2f} (p={zp[2]:.3f})")

    layer_list = sorted({r["layer"] for r in rows}) if sweep else layers
    print(f"\n{'L':>3s}  {'set':>7s}  {'n_lang':>6s}  {'meanΔ':>8s}  "
          f"{'CI95':>17s}  {'p_perm':>7s}  {'neg/n':>6s}  {'d':>6s}")
    print("-" * 70)
    out_rows = []
    for layer in layer_list:
        for label, keep in [("matched", kept), ("full", None)]:
            deltas = per_language_delta(rows, layer, keep=keep)
            if len(deltas) < 4:
                continue
            s = infer(deltas)
            star = ("***" if s["p_perm"] < .001 else "**" if s["p_perm"] < .01
                    else "*" if s["p_perm"] < .05 else "ns")
            print(f"L{layer:02d}  {label:>7s}  {s['n_lang']:>6d}  {s['mean']:>+8.4f}  "
                  f"[{s['ci_lo']:+.4f},{s['ci_hi']:+.4f}]  {s['p_perm']:>6.4f}{star:>3s}  "
                  f"{s['n_neg']:>2d}/{s['n_lang']:<2d}  {s['cohens_d']:>+6.2f}")
            out_rows.append({"model": safe, "layer": layer, "set": label, **s})

    # Strictest confound control: within-language covariate-adjusted mixed model
    print("\nCovariate-adjusted mixed model "
          "(d_en ~ category + within-lang length + within-lang zipf + (1|lang)):")
    adj_rows = []
    for layer in layer_list:
        adj = covariate_adjusted(rows, feats, layer)
        if adj is None:
            print(f"  L{layer:02d}: (no fit)")
            continue
        star = ("***" if adj["p"] < .001 else "**" if adj["p"] < .01
                else "*" if adj["p"] < .05 else "ns")
        print(f"  L{layer:02d}: cat beta={adj['beta']:+.4f}  p={adj['p']:.4g}{star:>3s}  "
              f"[{adj['via']}]")
        adj_rows.append({"model": safe, "layer": layer, "set": "adjusted",
                         "n_lang": "", "mean": adj["beta"], "ci_lo": "", "ci_hi": "",
                         "p_perm": adj["p"], "n_neg": "", "cohens_d": ""})

    suffix = f"_excl-{'-'.join(sorted(exclude))}" if exclude else ""
    path = os.path.join(RESULTS_DIR, f"stats_matched_{safe}{suffix}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "layer", "set", "n_lang", "mean",
                                          "ci_lo", "ci_hi", "p_perm", "n_neg", "cohens_d"])
        w.writeheader(); w.writerows(out_rows + adj_rows)
    print(f"\nSaved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all")
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--sweep", action="store_true", help="all layers")
    ap.add_argument("--exclude-langs", nargs="*", default=[],
                    help="drop these languages (sensitivity check; writes *_excl-<langs>.csv)")
    args = ap.parse_args()
    keys = list(MODEL_SAFE) if args.model == "all" else [args.model]
    for k in keys:
        if not os.path.exists(os.path.join(RESULTS_DIR, f"d_en_{MODEL_SAFE[k]}.csv")):
            print(f"[skip] no d_en for {k}"); continue
        layers = args.layers if args.layers is not None else DEFAULT_LAYERS[k]
        run(k, layers, sweep=args.sweep, exclude=tuple(args.exclude_langs))


if __name__ == "__main__":
    main()
