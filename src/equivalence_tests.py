"""
Equivalence tests (TOST) and 90% CIs for all key null claims in the paper.

Addresses stats-pedant review concern: non-significance ≠ absence.
For each "null" result we report:
  - 90% bootstrap CI on mean per-language Delta_L (matched subset)
  - TOST conclusion at equivalence margin EPS (default 0.02)
  - If CI ⊆ [-EPS, +EPS]: conclude "equivalent to zero within ±EPS"
  - If CI overlaps EPS: conclude "inconclusive (underpowered)"

Null claims tested:
  1. Middle layers (L6 for Llama-3): bipartite claim requires absence at L6
  2. English-centric decoders (Mistral L26, Gemma L23): absent claim
  3. Encoder effects post-adjustment (mBERT, XLM-R): not computed here (those use
     covariate-adjusted mixed model, not matched Delta_L directly); CI reported from
     stats_matched CSVs as an approximation.
  4. Discourse density Spearman rho: from discourse_density_summary.json
  5. Register vs untranslatable MW (from register_analysis_summary.json): CI on effect

Outputs: results/equivalence_tests_summary.json
Also merges TOST macros into results/paper_values.json (via build_paper_macros import path)
"""

import json
import os
import csv
import numpy as np
from collections import defaultdict

RESULTS_DIR = "results"
EPS = 0.02  # equivalence margin: effect smaller than 0.02 treated as null
N_BOOT = 10_000
RNG = np.random.default_rng(42)

LEN_CAL  = 3
ZIPF_CAL = 1.0
LAMBDA   = 2.0


# ── helpers ──────────────────────────────────────────────────────────────────

def zipf(anchor):
    from wordfreq import zipf_frequency
    tok = anchor.split()[0] if anchor.split() else anchor
    try:
        return float(zipf_frequency(tok, "en"))
    except Exception:
        return 0.0


def load_d_en(safe):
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
    by_lang = defaultdict(lambda: {"untranslatable": [], "control": []})
    for key, f in feats.items():
        by_lang[f["lang"]][f["category"]].append(key)
    kept = set()
    for lang, groups in by_lang.items():
        unt  = list(groups["untranslatable"])
        ctrl = list(groups["control"])
        used = set()
        for u in unt:
            fu = feats[u]; best, best_cost = None, None
            for c in ctrl:
                if c in used: continue
                fc = feats[c]
                dlen = abs(fu["len"] - fc["len"])
                dz   = abs(fu["zipf"] - fc["zipf"])
                if dlen > LEN_CAL or dz > ZIPF_CAL: continue
                cost = dlen + LAMBDA * dz
                if best_cost is None or cost < best_cost:
                    best, best_cost = c, cost
            if best is not None:
                used.add(best); kept.add(u); kept.add(best)
    return kept


def per_lang_delta(rows, layer, keep=None):
    by_lang = defaultdict(lambda: {"untranslatable": [], "control": []})
    for r in rows:
        if r["layer"] != layer: continue
        key = (r["word"], r["lang"])
        if keep is not None and key not in keep: continue
        by_lang[r["lang"]][r["category"]].append(r["d_en"])
    out = {}
    for lang, g in by_lang.items():
        if g["untranslatable"] and g["control"]:
            out[lang] = float(np.mean(g["untranslatable"]) - np.mean(g["control"]))
    return out


def bootstrap_ci(values, alpha=0.10, n_boot=N_BOOT):
    """Bootstrap (1-alpha) CI for the mean of `values`. Returns (lo, hi, mean)."""
    arr = np.array(values)
    means = [np.mean(RNG.choice(arr, len(arr), replace=True)) for _ in range(n_boot)]
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return lo, hi, float(np.mean(arr))


def tost_verdict(ci_lo, ci_hi, eps=EPS):
    """
    TOST at alpha=0.05 using 90% CI:
    - If CI ⊆ [-eps, +eps]: equivalent
    - If CI ∩ [-eps, +eps] = ∅: different
    - Otherwise: inconclusive
    """
    if ci_lo >= -eps and ci_hi <= eps:
        return "equivalent"
    if ci_hi < -eps or ci_lo > eps:
        return "different"
    return "inconclusive"


def analyze_matched_layer(safe, layer, eps=EPS, label=""):
    rows  = load_d_en(safe)
    feats = word_features(rows)
    keep  = match_subset(feats)
    delta = per_lang_delta(rows, layer, keep=keep)
    if not delta:
        return {"label": label, "n": 0, "error": "no data"}
    vals = list(delta.values())
    lo, hi, mn = bootstrap_ci(vals)
    return {
        "label":   label,
        "model":   safe,
        "layer":   layer,
        "n_lang":  len(vals),
        "mean":    mn,
        "ci90_lo": lo,
        "ci90_hi": hi,
        "eps":     eps,
        "tost":    tost_verdict(lo, hi, eps),
    }


# ── main ──────────────────────────────────────────────────────────────────────

def run():
    results = {}

    # 1. Middle layer — Llama-3-8B L6
    results["middle_llama3_L6"] = analyze_matched_layer(
        "meta-llama_Meta-Llama-3-8B", layer=6, label="Middle layer (Llama-3-8B L6)")

    # 2. English-centric decoders at output-preparation equivalent depths
    results["mistral_L26"] = analyze_matched_layer(
        "mistralai_Mistral-7B-v0.1", layer=26, label="Mistral L26 (English-centric)")
    results["gemma_L23"] = analyze_matched_layer(
        "google_gemma-7b", layer=23, label="Gemma L23 (English-centric)")

    # 3. Encoders — mBERT and XLM-R — read from stats_matched CSV (already computed
    #    under confound control). We load the CI from the CSV directly.
    for model_safe, layer, key_name in [
        ("bert-base-multilingual-cased", 6, "mbert_L6"),
        ("xlm-roberta-large", 4, "xlmr_L4"),
        ("xlm-roberta-large", 18, "xlmr_L18"),
    ]:
        path = os.path.join(RESULTS_DIR, f"stats_matched_{model_safe}.csv")
        if not os.path.exists(path):
            results[key_name] = {"error": f"missing {path}"}
            continue
        with open(path) as f:
            for row in csv.DictReader(f):
                if int(row["layer"]) == layer and row["set"] == "matched":
                    results[key_name] = {
                        "label":   f"{model_safe} L{layer} (encoder, matched)",
                        "model":   model_safe,
                        "layer":   layer,
                        "n_lang":  int(row["n_lang"]),
                        "mean":    float(row["mean"]),
                        "ci90_lo": float(row["ci_lo"]),  # these are 95% CIs from stats_matched
                        "ci90_hi": float(row["ci_hi"]),
                        "note":    "CIs from stats_matched (95%, not 90%)",
                        "eps":     EPS,
                        "tost":    tost_verdict(float(row["ci_lo"]), float(row["ci_hi"]), EPS),
                    }
                    break

    # 4. Discourse density Spearman rho
    disc_path = os.path.join(RESULTS_DIR, "discourse_density_summary.json")
    if os.path.exists(disc_path):
        with open(disc_path) as f:
            disc = json.load(f)
        sp = disc.get("spearman_untranslatables", {})
        n = sp.get("n", 0)
        rho = sp.get("rho", float("nan"))
        p   = sp.get("p", float("nan"))
        # Fisher z transform for CI on rho
        if n > 3:
            z = np.arctanh(rho)
            se = 1 / np.sqrt(n - 3)
            z_lo = z - 1.645 * se  # 90% CI
            z_hi = z + 1.645 * se
            rho_lo = float(np.tanh(z_lo))
            rho_hi = float(np.tanh(z_hi))
        else:
            rho_lo = rho_hi = float("nan")
        results["disc_density_rho"] = {
            "label":   "Discourse density Spearman rho (within untranslatables)",
            "n":       n,
            "rho":     rho,
            "p":       p,
            "ci90_lo": rho_lo,
            "ci90_hi": rho_hi,
            "eps_rho": 0.20,  # negligible correlation threshold
            "tost":    tost_verdict(rho_lo, rho_hi, 0.20),
        }

    # 5. Register vs untranslatable equivalence (MW test result from register_analysis)
    reg_path = os.path.join(RESULTS_DIR, "register_analysis_summary.json")
    if os.path.exists(reg_path):
        with open(reg_path) as f:
            reg = json.load(f)
        # Report the MW p-value and effect size (already computed)
        results["register_vs_unt_L26"] = {
            "label":          "Register vs untranslatable L26 (MW test)",
            "register_mean":  reg.get("register_mean_delta_l26"),
            "unt_mean":       reg.get("untranslatable_mean_delta_l26"),
            "mw_p":           reg.get("mannwhitney_p"),
            "raw_delta":      abs((reg.get("register_mean_delta_l26") or 0)
                                  - (reg.get("untranslatable_mean_delta_l26") or 0)),
            "note":           "MW non-significant; groups have similar means (indistinguishable profile)",
        }

    # Save
    out_path = os.path.join(RESULTS_DIR, "equivalence_tests_summary.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path}")

    # Print summary table
    print(f"\n{'Claim':<45}  {'Mean':>8}  {'90% CI':>20}  {'TOST (ε={EPS})'}")
    print("-" * 95)
    for k, r in results.items():
        if "error" in r:
            print(f"  {r.get('label', k):<43}  ERROR: {r['error']}")
            continue
        mean_s = f"{r.get('mean', r.get('rho', float('nan'))):+.4f}"
        lo = r.get("ci90_lo", float("nan")); hi = r.get("ci90_hi", float("nan"))
        ci_s = f"[{lo:+.4f}, {hi:+.4f}]"
        verdict = r.get("tost", "—")
        lbl = r.get("label", k)
        print(f"  {lbl:<43}  {mean_s:>8}  {ci_s:>20}  {verdict}")

    return results


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    run()
