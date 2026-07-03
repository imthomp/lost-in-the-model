"""
Review-5 robustness analyses on the primary matched decoder result (Llama-3.1, L26).

Two reviewer concerns, both answerable on cached CPU data:

(#2) The anchor-LENGTH confound and the "power" explanation for caliper failures.
   - For every caliper setting we record n_pairs / n_lang so the claim that strict
     settings fail for *power* (not because the effect vanishes) is empirical, not
     asserted.
   - We add a NONLINEAR length adjustment: the mixed model gains a quadratic
     within-language length term, testing whether a curved length-d_en relation
     (a 2-word vs 6-word gloss not scaling additively) is masking the contrast.
     If the category coefficient survives with length + length^2 controlled, the
     residual is not a linear-adjustment artifact.

(#8) The DOMAIN confound: controls are all emotion words; untranslatables are
   domain-heterogeneous. We use Brysbaert et al. (2014) concreteness as an
   objective domain axis (concrete cultural nouns are already a SEPARATE tier and
   are NOT in this contrast). We report:
     - concreteness balance (untranslatable vs control anchors),
     - a concreteness-adjusted mixed model (add within-language concreteness),
     - an ABSTRACT-only matched subset (drop the most concrete untranslatables),
   and check whether L26 Delta_L survives each.

CPU only. Output: results/review5_analyses.json
"""

import csv
import json
import os

import numpy as np

import stats_matched as sm

MODEL = "llama31"
LAYER = 26
DATA_DIR = "data"
RESULTS_DIR = "results"


# ---------------------------------------------------------------------------
# concreteness lookup
# ---------------------------------------------------------------------------
def load_concreteness():
    path = os.path.join(DATA_DIR, "concreteness_brysbaert.csv")
    d = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                d[r["word"].lower()] = float(r["conc_mean"])
            except (ValueError, KeyError):
                continue
    return d


def anchor_concreteness(anchor, conc):
    """Concreteness of an anchor: pick the in-lexicon content token with the
    highest rating-coverage; fall back to the longest in-lexicon token, then NaN."""
    toks = [t.strip(".,;:'\"()-").lower() for t in anchor.split()]
    cands = [conc[t] for t in toks if t in conc]
    if cands:
        # longest matching token is usually the head noun/concept
        best_tok = max((t for t in toks if t in conc), key=len)
        return conc[best_tok]
    return float("nan")


# ---------------------------------------------------------------------------
# nonlinear (quadratic-length) and concreteness-adjusted mixed models
# ---------------------------------------------------------------------------
def adjusted_model(rows, feats, layer, conc=None, extra="", nonlinear=False):
    """Within-language covariate-adjusted mixed model for the category effect.
    extra: additional RHS terms (e.g. '+ conc_c'). nonlinear adds length_c2."""
    import warnings; warnings.filterwarnings("ignore")
    import pandas as pd, statsmodels.formula.api as smf

    data = [r for r in rows if r["layer"] == layer]
    rec = {
        "d_en":   [r["d_en"] for r in data],
        "cat":    [1 if r["category"] == "untranslatable" else 0 for r in data],
        "length": [feats[(r["word"], r["lang"])]["len"]  for r in data],
        "zipf":   [feats[(r["word"], r["lang"])]["zipf"] for r in data],
        "lang":   [r["lang"] for r in data],
    }
    if conc is not None:
        rec["conc"] = [anchor_concreteness(feats[(r["word"], r["lang"])]["anchor"], conc)
                       for r in data]
    df = pd.DataFrame(rec)
    if conc is not None:
        df = df.dropna(subset=["conc"])
    for col in ("length", "zipf") + (("conc",) if conc is not None else ()):
        df[col + "_c"] = df[col] - df.groupby("lang")[col].transform("mean")
    df["length_c2"] = df["length_c"] ** 2

    rhs = "cat + length_c + zipf_c"
    if nonlinear:
        rhs += " + length_c2"
    rhs += extra
    try:
        m = smf.mixedlm(f"d_en ~ {rhs}", df, groups=df["lang"]).fit(reml=True, method="lbfgs")
        return {"beta": float(m.params["cat"]), "p": float(m.pvalues["cat"]),
                "n_obs": int(len(df)), "rhs": rhs, "via": "mixedlm"}
    except Exception:
        m = smf.ols(f"d_en ~ {rhs} + C(lang)", df).fit(
            cov_type="cluster", cov_kwds={"groups": df["lang"]})
        return {"beta": float(m.params["cat"]), "p": float(m.pvalues["cat"]),
                "n_obs": int(len(df)), "rhs": rhs, "via": "ols_fe"}


# ---------------------------------------------------------------------------
def main():
    safe = sm.MODEL_SAFE[MODEL]
    rows = sm.load_rows(safe)
    feats = sm.word_features(rows)
    conc = load_concreteness()

    out = {"model": safe, "layer": LAYER}

    # ===== (#2) length nonlinearity + power =====
    print("="*72, "\n(#2) LENGTH CONFOUND\n", "="*72)
    base = sm.covariate_adjusted(rows, feats, LAYER)              # linear len + zipf
    quad = adjusted_model(rows, feats, LAYER, nonlinear=True)     # + length^2
    print(f"  linear-adjusted    : beta={base['beta']:+.4f} p={base['p']:.4g} [{base['via']}]")
    print(f"  +quadratic length  : beta={quad['beta']:+.4f} p={quad['p']:.4g} ({quad['rhs']})")
    out["len_adjust"] = {"linear": base, "quadratic": quad}

    # power audit: n at every caliper from the existing sweep
    sweep_path = os.path.join(RESULTS_DIR, "sensitivity_matched.json")
    power = []
    if os.path.exists(sweep_path):
        sw = json.load(open(sweep_path))["caliper_sweep"]
        for s in sw:
            sig = s["p_perm"] < 0.05
            power.append({"len_cal": s["len_cal"], "zipf_cal": s["zipf_cal"],
                          "mean": s["mean"], "p_perm": s["p_perm"],
                          "n_lang": s["n_lang"], "n_pairs": s["n_pairs"], "sig": sig})
        sig_pairs = [p["n_pairs"] for p in power if p["sig"]]
        ns_pairs  = [p["n_pairs"] for p in power if not p["sig"]]
        out["power_audit"] = {
            "sweep": power,
            "n_settings": len(power),
            "n_sig": sum(p["sig"] for p in power),
            "mean_npairs_sig": float(np.mean(sig_pairs)) if sig_pairs else None,
            "mean_npairs_ns":  float(np.mean(ns_pairs))  if ns_pairs  else None,
            "all_means_negative": all(p["mean"] < 0 for p in power),
            "min_npairs_sig": int(min(sig_pairs)) if sig_pairs else None,
            "max_npairs_ns":  int(max(ns_pairs))  if ns_pairs  else None,
        }
        print(f"  caliper sweep: {out['power_audit']['n_sig']}/{len(power)} significant; "
              f"all means negative: {out['power_audit']['all_means_negative']}")
        print(f"    mean n_pairs  sig={out['power_audit']['mean_npairs_sig']}  "
              f"ns={out['power_audit']['mean_npairs_ns']}")

    # ===== (#8) domain / concreteness =====
    print("="*72, "\n(#8) DOMAIN CONFOUND (concreteness)\n", "="*72)
    # balance
    def cvals(cat):
        vs = [anchor_concreteness(f["anchor"], conc)
              for f in feats.values() if f["category"] == cat]
        return [v for v in vs if v == v]  # drop NaN
    cu, cc = cvals("untranslatable"), cvals("control")
    from scipy import stats as sc
    t, p = sc.ttest_ind(cu, cc, equal_var=False)
    out["concreteness_balance"] = {
        "untr_mean": float(np.mean(cu)), "ctrl_mean": float(np.mean(cc)),
        "untr_n": len(cu), "ctrl_n": len(cc), "welch_p": float(p)}
    print(f"  concreteness: untr {np.mean(cu):.2f} (n={len(cu)}) vs "
          f"ctrl {np.mean(cc):.2f} (n={len(cc)})  Welch p={p:.3f}")

    # concreteness-adjusted model
    cadj = adjusted_model(rows, feats, LAYER, conc=conc, extra=" + conc_c")
    print(f"  concreteness-adjusted: beta={cadj['beta']:+.4f} p={cadj['p']:.4g} "
          f"(n_obs={cadj['n_obs']}) [{cadj['via']}]")
    out["conc_adjust"] = cadj

    # abstract-only subset: drop untranslatables more concrete than the controls'
    # 90th percentile (keeps the contrast within the controls' abstract range)
    ctrl_thresh = float(np.percentile(cc, 90))
    abstract_keep = set()
    for key, f in feats.items():
        if f["category"] == "control":
            abstract_keep.add(key)
        elif f["category"] == "untranslatable":
            c = anchor_concreteness(f["anchor"], conc)
            if not (c == c) or c <= ctrl_thresh:   # keep if NaN or within range
                abstract_keep.add(key)
    # match within the abstract subset, then per-language Delta_L
    abs_feats = {k: v for k, v in feats.items() if k in abstract_keep}
    kept_abs = sm.match_subset(abs_feats)
    deltas_abs = sm.per_language_delta(rows, LAYER, kept_abs)
    s_abs = sm.infer(deltas_abs)
    n_dropped = sum(1 for f in feats.values() if f["category"] == "untranslatable") \
        - sum(1 for k in abstract_keep if feats[k]["category"] == "untranslatable")
    out["abstract_subset"] = {
        "ctrl_p90_concreteness": ctrl_thresh, "n_untr_dropped": int(n_dropped),
        "n_lang": s_abs["n_lang"], "mean": s_abs["mean"], "p_perm": s_abs["p_perm"],
        "ci_lo": s_abs["ci_lo"], "ci_hi": s_abs["ci_hi"], "n_neg": s_abs["n_neg"]}
    print(f"  abstract-only (drop {n_dropped} most-concrete untr; thresh={ctrl_thresh:.2f}): "
          f"mean={s_abs['mean']:+.4f} p={s_abs['p_perm']:.4f} "
          f"n_lang={s_abs['n_lang']} neg={s_abs['n_neg']}")

    path = os.path.join(RESULTS_DIR, "review5_analyses.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
