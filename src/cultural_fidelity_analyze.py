"""
Cultural-fidelity ANALYSIS (Tier 2a, step 3 of 3): link behavior to geometry.

Tests the behavioral consequence of output-preparation flattening: among
UNTRANSLATABLE words, does stronger English-anchoring (lower d_en at the
output-preparation layers) predict LOWER judge-rated cultural fidelity and
MORE gloss-collapse in the model's own native-language explanation?

Sign of the prediction:
  d_en high  = farther from the English anchor = less flattened
             -> the explanation should be MORE culturally specific (higher
                fidelity, lower collapse).
  So we expect  corr(d_en, cultural_fidelity) > 0  and
                corr(d_en, gloss_collapse)   < 0  among untranslatables.

Controls are exact translations (their faithful explanation just IS the gloss),
so they are the comparison floor, not part of the primary correlation.

Reports:
  * untranslatable vs control mean fidelity / collapse (sanity: untr should be
    the interesting, more variable group)
  * Spearman corr of d_en (per word, at each output-prep layer + L26 focus)
    with fidelity and collapse, among untranslatables
  * partial correlation controlling anchor length + Zipf frequency
  * native vs english prompt condition

CPU only. Run after cultural_fidelity_judge.py has produced its CSV.

Usage:
    python src/cultural_fidelity_analyze.py --gen-tag llama31-instruct \
        --d-en-model meta-llama_Llama-3.1-8B --layers 21 26 31
"""

import argparse
import csv
import os
import numpy as np
from collections import defaultdict
from scipy import stats as sc

RESULTS_DIR = "results"


def load_judge(gen_tag, condition):
    path = os.path.join(RESULTS_DIR, f"cultural_judge_{gen_tag}.csv")
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["condition"] != condition or r["raw_ok"] != "1":
                continue
            try:
                r["cultural_fidelity"] = float(r["cultural_fidelity"])
                r["gloss_collapse"] = float(r["gloss_collapse"])
            except ValueError:
                continue
            rows.append(r)
    return rows


def load_d_en(d_en_model, layer):
    path = os.path.join(RESULTS_DIR, f"d_en_{d_en_model}.csv")
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) == layer:
                out[(r["word"], r["lang"])] = float(r["d_en"])
    return out


def zipf(anchor):
    from wordfreq import zipf_frequency
    tok = anchor.split()[0] if anchor.split() else anchor
    try:
        return float(zipf_frequency(tok, "en"))
    except Exception:
        return 0.0


def partial_spearman(x, y, covars):
    """Spearman partial correlation of x,y controlling covars (list of arrays)."""
    from numpy.linalg import lstsq
    def resid(v):
        rv = sc.rankdata(v)
        C = np.column_stack([sc.rankdata(c) for c in covars] + [np.ones(len(v))])
        beta, *_ = lstsq(C, rv, rcond=None)
        return rv - C @ beta
    rx, ry = resid(x), resid(y)
    r, p = sc.pearsonr(rx, ry)
    return r, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-tag", required=True)
    ap.add_argument("--d-en-model", default="meta-llama_Llama-3.1-8B")
    ap.add_argument("--layers", type=int, nargs="+", default=[21, 26, 31])
    ap.add_argument("--condition", default="native", choices=["native", "english"])
    args = ap.parse_args()

    judged = load_judge(args.gen_tag, args.condition)
    by_cat = defaultdict(list)
    for r in judged:
        by_cat[r["category"]].append(r)

    print(f"\n{'='*68}\nCultural fidelity analysis: {args.gen_tag} "
          f"({args.condition} prompt)\nd_en geometry: {args.d_en_model}\n{'='*68}")
    for cat in ("untranslatable", "control"):
        rs = by_cat.get(cat, [])
        if not rs:
            continue
        fid = [r["cultural_fidelity"] for r in rs]
        col = [r["gloss_collapse"] for r in rs]
        print(f"  {cat:14s} n={len(rs):3d}  mean_fidelity={np.mean(fid):.2f}  "
              f"collapse_rate={np.mean(col):.2f}")
    u = by_cat.get("untranslatable", [])
    c = by_cat.get("control", [])
    if u and c:
        t, p = sc.mannwhitneyu([r["cultural_fidelity"] for r in u],
                               [r["cultural_fidelity"] for r in c])
        print(f"  untr vs ctrl fidelity (Mann-Whitney): U p={p:.4g}")

    # Correlate d_en with fidelity/collapse among UNTRANSLATABLES
    print(f"\n  Among untranslatables, corr(d_en, behavior) by layer "
          f"(expect fidelity>0, collapse<0):")
    print(f"  {'L':>3s}  {'n':>3s}  {'rho(d_en,fidelity)':>20s}  {'rho(d_en,collapse)':>20s}  "
          f"{'fidelity|len,zipf':>18s}")
    for layer in args.layers:
        d_en = load_d_en(args.d_en_model, layer)
        xs, fid, col, length, zp = [], [], [], [], []
        for r in u:
            key = (r["word"], r["lang"])
            if key not in d_en:
                continue
            xs.append(d_en[key]); fid.append(r["cultural_fidelity"])
            col.append(r["gloss_collapse"])
            length.append(len(r["anchor"])); zp.append(zipf(r["anchor"]))
        if len(xs) < 8:
            print(f"  L{layer:02d}  n={len(xs)} (too few)")
            continue
        xs = np.array(xs); fid = np.array(fid); col = np.array(col)
        rf, pf = sc.spearmanr(xs, fid)
        rc, pc = sc.spearmanr(xs, col)
        rfp, pfp = partial_spearman(xs, fid, [np.array(length), np.array(zp)])
        print(f"  L{layer:02d}  {len(xs):>3d}  {rf:>+8.3f} (p={pf:.3f})    "
              f"{rc:>+8.3f} (p={pc:.3f})    {rfp:>+8.3f} (p={pfp:.3f})")

    print("\nDone. (Positive d_en-fidelity / negative d_en-collapse among "
          "untranslatables = flattening has a behavioral consequence.)")


if __name__ == "__main__":
    main()
