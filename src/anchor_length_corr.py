"""
Per-(model, layer) correlation between per-language Delta_L and the
within-language untranslatable-minus-control anchor-length difference.

This is the ``rho_len'' robustness check cited in the paper: it asks whether
the flattening effect at a given layer is tracking anchor length across
languages. Reads only committed artifacts (d_en CSVs + anchor lengths from
lexical_confounds.csv); CPU-only.

Emits results/anchor_length_corr_summary.json:
  { "<model_key>": { "<layer>": {"rho": ..., "p": ..., "n": ...}, ... }, ... }
so build_paper_macros.py can read the exact value at any layer the prose cites.

Usage: python src/anchor_length_corr.py
"""
import collections
import csv
import json
import os

import numpy as np
from scipy.stats import spearmanr

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")

# model_key -> d_en CSV file
DEN = {
    "mbert": "d_en_bert-base-multilingual-cased.csv",
    "xlmr": "d_en_xlm-roberta-large.csv",
    "llama3": "d_en_meta-llama_Meta-Llama-3-8B.csv",
    "aya": "d_en_CohereForAI_aya-expanse-8b.csv",
}


def read_csv(fname):
    with open(os.path.join(RESULTS, fname)) as f:
        return list(csv.DictReader(f))


def anchor_length_diff():
    """Per-language mean(untr anchor len) - mean(ctrl anchor len)."""
    rows = [r for r in read_csv("lexical_confounds.csv")
            if r["model"] == "mbert"
            and r["category"] in ("untranslatable", "control")]
    bl = collections.defaultdict(lambda: {"u": [], "c": []})
    for r in rows:
        bl[r["lang"]]["u" if r["category"] == "untranslatable" else "c"].append(
            float(r["anchor_length"]))
    return {lg: np.mean(v["u"]) - np.mean(v["c"])
            for lg, v in bl.items() if v["u"] and v["c"]}


def per_lang_delta(rows, layer):
    bl = collections.defaultdict(lambda: {"u": [], "c": []})
    for x in rows:
        if int(x["layer"]) == layer and x["category"] in ("untranslatable", "control"):
            bl[x["lang"]]["u" if x["category"] == "untranslatable" else "c"].append(
                float(x["d_en"]))
    return {lg: np.mean(v["u"]) - np.mean(v["c"])
            for lg, v in bl.items() if v["u"] and v["c"]}


def main():
    lendiff = anchor_length_diff()
    out = {}
    for key, fname in DEN.items():
        path = os.path.join(RESULTS, fname)
        if not os.path.exists(path):
            continue
        rows = read_csv(fname)
        layers = sorted({int(x["layer"]) for x in rows})
        out[key] = {}
        for lay in layers:
            dl = per_lang_delta(rows, lay)
            langs = [lg for lg in dl if lg in lendiff]
            if len(langs) < 5:
                continue
            rho, p = spearmanr([lendiff[lg] for lg in langs],
                               [dl[lg] for lg in langs])
            out[key][str(lay)] = {"rho": float(rho), "p": float(p),
                                  "n": len(langs)}
        # report the layers the paper references
        for lay in (1, 6, 26):
            if str(lay) in out[key]:
                v = out[key][str(lay)]
                print(f"{key:7s} L{lay:<2d}: rho={v['rho']:+.3f} p={v['p']:.3f} n={v['n']}")
    sp = os.path.join(RESULTS, "anchor_length_corr_summary.json")
    with open(sp, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {sp}")


if __name__ == "__main__":
    main()
