"""
Significance tests backing the LoRA double-dissociation prose.

  (1) Per-layer Delta_L significance (L21-31) before vs after native LoRA:
      per-language sign-flip permutation on Delta_L (same test as stats_matched.py,
      full word set).
  (2) Native vs English-control LoRA at L6: paired per-language sign-flip test
      on the Delta_L change (native change minus English-control change).

Reads:  results/d_en_meta-llama_Meta-Llama-3-8B.csv (base),
        results/lora_d_en.csv (native LoRA), results/lora_control_d_en.csv (English LoRA)
Output: results/lora_significance.json
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from stats_matched import infer, per_language_delta  # noqa: E402

RESULTS = "results"


def load(fn):
    rows = []
    for r in csv.DictReader(open(os.path.join(RESULTS, fn), encoding="utf-8")):
        if r["category"] in ("untranslatable", "control"):
            r["layer"] = int(r["layer"]); r["d_en"] = float(r["d_en"])
            rows.append(r)
    return rows


def main():
    native = load("lora_d_en.csv")
    keep = {(r["word"], r["lang"]) for r in native}
    base = [r for r in load("d_en_meta-llama_Meta-Llama-3-8B.csv")
            if (r["word"], r["lang"]) in keep]
    en = load("lora_control_d_en.csv")

    per_layer = {}
    for L in range(21, 32):
        pb = infer(per_language_delta(base, L))["p_perm"]
        pn = infer(per_language_delta(native, L))["p_perm"]
        per_layer[L] = {"p_base": pb, "p_native": pn}
        print(f"L{L}: base p={pb:.4f}  native-LoRA p={pn:.4f}")

    L = 6
    db, dn, de = (per_language_delta(x, L) for x in (base, native, en))
    langs = sorted(set(db) & set(dn) & set(de))
    diff = {lg: (dn[lg] - db[lg]) - (de[lg] - db[lg]) for lg in langs}
    s = infer(diff)
    print(f"L6 native-vs-English change: mean={s['mean']:+.4f} p={s['p_perm']:.4g} "
          f"n_lang={s['n_lang']}")

    out = {
        "n_words": len(keep),
        "per_layer": per_layer,
        "base_n_p001_out": int(sum(v["p_base"] < 0.001 for v in per_layer.values())),
        "base_n_sig_out": int(sum(v["p_base"] < 0.05 for v in per_layer.values())),
        "native_n_sig_out": int(sum(v["p_native"] < 0.05 for v in per_layer.values())),
        "base_max_p_out": max(v["p_base"] for v in per_layer.values()),
        "native_min_p_out": min(v["p_native"] for v in per_layer.values()),
        "l6_native_vs_en": {k: (float(v) if isinstance(v, (float, np.floating)) else int(v))
                            for k, v in s.items()},
    }
    json.dump(out, open(os.path.join(RESULTS, "lora_significance.json"), "w"), indent=2)
    print("Saved results/lora_significance.json")


if __name__ == "__main__":
    main()
