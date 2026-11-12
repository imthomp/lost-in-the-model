"""
Sensitivity analyses for the matched decoder result (reviewer #4b):
  (1) Caliper-width sensitivity -- does the Llama-3.1 L26 matched Delta_L survive
      across a grid of (LEN_CAL, ZIPF_CAL) matching tolerances?
  (2) High-English-currency exclusion -- does the result hold after dropping
      untranslatables that have entered English as loanwords (the items whose
      "untranslatability" is most arguable, e.g. saudade, schadenfreude)?

Both reuse the exact matched-analysis machinery in stats_matched.py. CPU only.

Usage:  python src/sensitivity_matched.py
Output: results/sensitivity_matched.json
"""

import json
import os

import stats_matched as sm

MODEL = "llama31"
LAYER = 26

# Untranslatables with substantial English currency (in Merriam-Webster / common
# English usage); their lexical "gap" is the most arguable. Intersected with the
# dataset at runtime so the list is transparent and self-documenting.
LOANWORDS = {
    "saudade", "schadenfreude", "hygge", "zeitgeist", "wanderlust", "angst",
    "doppelganger", "doppelgänger", "kitsch", "gestalt", "leitmotif", "ennui",
    "ikigai", "wabi-sabi", "lagom", "fika", "gemütlichkeit", "fernweh",
    "kummerspeck", "déjà vu", "deja vu", "smorgasbord", "verklempt",
}


def run_one(rows, feats):
    kept = sm.match_subset(feats)
    deltas = sm.per_language_delta(rows, LAYER, kept)
    s = sm.infer(deltas)
    n_pairs = len(kept) // 2
    return {"mean": s["mean"], "p_perm": s["p_perm"],
            "n_lang": len(deltas), "n_pairs": n_pairs}


def main():
    safe = sm.MODEL_SAFE[MODEL]
    rows = sm.load_rows(safe)
    feats = sm.word_features(rows)

    out = {"model": safe, "layer": LAYER, "caliper_sweep": [], "loanword_exclusion": {}}

    # (1) caliper grid
    base_len, base_zipf = sm.LEN_CAL, sm.ZIPF_CAL
    for lc in (2, 3, 4, 5):
        for zc in (0.75, 1.0, 1.5):
            sm.LEN_CAL, sm.ZIPF_CAL = lc, zc
            r = run_one(rows, feats)
            r.update({"len_cal": lc, "zipf_cal": zc})
            out["caliper_sweep"].append(r)
            print(f"  caliper len<={lc} zipf<={zc}: mean={r['mean']:+.4f} "
                  f"p={r['p_perm']:.4f} n_lang={r['n_lang']} n_pairs={r['n_pairs']}")
    sm.LEN_CAL, sm.ZIPF_CAL = base_len, base_zipf

    # (2) loanword exclusion at default caliper
    present = sorted({r["word"] for r in rows
                      if r["word"].lower() in LOANWORDS
                      and r["category"] == "untranslatable"})
    excl = {w.lower() for w in present}
    rows_excl = [r for r in rows if r["word"].lower() not in excl]
    feats_excl = sm.word_features(rows_excl)
    base = run_one(rows, feats)
    after = run_one(rows_excl, feats_excl)
    out["loanword_exclusion"] = {
        "excluded_words": present, "n_excluded": len(present),
        "base": base, "after": after,
    }
    print(f"\n  loanwords excluded ({len(present)}): {present}")
    print(f"  base : mean={base['mean']:+.4f} p={base['p_perm']:.4f} n_lang={base['n_lang']}")
    print(f"  after: mean={after['mean']:+.4f} p={after['p_perm']:.4f} n_lang={after['n_lang']}")

    os.makedirs(sm.RESULTS_DIR, exist_ok=True)
    path = os.path.join(sm.RESULTS_DIR, "sensitivity_matched.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
