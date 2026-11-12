"""
Steering failure analysis (reviewer #4d Tier-2): of the 21 languages in the
steering set, which switch to native output under anti_flatten and which do not,
and is there a systematic pattern? Operates on the existing mediation jsonl
(CPU). Result: the non-switchers are dominated by under-sampled languages (few
test words), with only a couple resisting at adequate sample size.

Usage:  python src/steering_failure.py
Output: results/steering_failure_summary.json
"""

import collections
import json
import os

from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0
RESULTS = "results"
TAG = "mediation_llama31-instruct"
PEAK_ALPHA = 0.04
MIN_N = 3   # "adequately sampled" threshold


def main():
    rows = [json.loads(l) for l in open(os.path.join(RESULTS, f"mediation_gen_{TAG}.jsonl"))]
    by_lang = collections.defaultdict(lambda: [0, 0])  # lang -> [native, total]
    for r in rows:
        if r["steer_mode"] != "anti_flatten" or abs(float(r["alpha"]) - PEAK_ALPHA) > 1e-9:
            continue
        g = r["generation"].strip()
        if len(g) < 15:
            continue
        try:
            d = detect(g)
        except Exception:
            continue
        by_lang[r["lang"]][1] += 1
        if d == r["lang"]:
            by_lang[r["lang"]][0] += 1

    switched = {l: (n, t) for l, (n, t) in by_lang.items() if n > 0}
    not_switched = {l: (n, t) for l, (n, t) in by_lang.items() if n == 0}
    undersampled = {l: nt for l, nt in not_switched.items() if nt[1] <= 2}
    resistant = {l: nt for l, nt in not_switched.items() if nt[1] >= MIN_N}

    out = {
        "peak_alpha": PEAK_ALPHA,
        "n_langs": len(by_lang),
        "n_switched": len(switched),
        "n_not_switched": len(not_switched),
        "n_undersampled_nonswitch": len(undersampled),
        "undersampled_langs": sorted(undersampled),
        "resistant_langs": sorted(resistant),  # adequately-sampled non-switchers
        "resistant_detail": {l: f"{nt[0]}/{nt[1]}" for l, nt in sorted(resistant.items())},
        "per_lang": {l: f"{nt[0]}/{nt[1]}" for l, nt in
                     sorted(by_lang.items(), key=lambda x: -x[1][0] / max(x[1][1], 1))},
    }
    json.dump(out, open(os.path.join(RESULTS, "steering_failure_summary.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
