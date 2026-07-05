"""
Steering dose-response figure: native-response rate vs steering magnitude alpha,
for each steering condition. Reads the mediation generations and detects the
language of each (unsteered + steered) explanation.

Output: results/steering_dose_response.png
Usage:  python src/plot_steering.py
"""
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0

RESULTS = "results"
TAG = "mediation_llama31-instruct"

STYLE = {
    "anti_flatten": ("anti-flatten (away from anchor)", "crimson", "-", "o"),
    "pro_flatten":  ("pro-flatten (toward anchor)",     "steelblue", "-", "s"),
    "random":       ("random (matched norm)",           "gray", "--", "^"),
    "probe":        ("orthogonal category ($\\approx$84$^\\circ$)", "darkorange", ":", "D"),
}


def native_rate(rows):
    nat = tot = 0
    for r in rows:
        g = r["generation"].strip()
        if len(g) < 15:
            continue
        try:
            d = detect(g)
        except Exception:
            continue
        tot += 1
        nat += (d == r["lang"])
    return (nat / tot if tot else np.nan, tot)


def main():
    rows = [json.loads(l) for l in open(os.path.join(RESULTS, f"mediation_gen_{TAG}.jsonl"))]
    by = defaultdict(list)
    for r in rows:
        by[(r["steer_mode"], float(r["alpha"]))].append(r)

    base_rate, _ = native_rate(by[("baseline", 0.0)])
    alphas = sorted({a for (m, a) in by if a > 0})

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for mode, (label, color, ls, mk) in STYLE.items():
        xs, ys = [0.0], [base_rate]
        for a in alphas:
            if (mode, a) in by:
                r, _ = native_rate(by[(mode, a)])
                xs.append(a); ys.append(r)
        ax.plot(xs, ys, color=color, linestyle=ls, marker=mk, label=label,
                linewidth=1.8, markersize=5)

    # Annotate the anti_flatten peak so the headline rate cannot be misread as
    # the (lower) tail of the curve at large alpha.
    if any(m == "anti_flatten" for m, _ in by):
        a_xs, a_ys = [], []
        for a in alphas:
            if ("anti_flatten", a) in by:
                r, _ = native_rate(by[("anti_flatten", a)])
                a_xs.append(a); a_ys.append(r)
        pk = int(np.argmax(a_ys))
        ax.annotate(f"peak {a_ys[pk]:.2f} @ $\\alpha$={a_xs[pk]:g}",
                    xy=(a_xs[pk], a_ys[pk]), xytext=(a_xs[pk], a_ys[pk] + 0.18),
                    ha="center", fontsize=10,
                    arrowprops=dict(arrowstyle="->", lw=0.8))

    ax.set_xlabel(r"steering magnitude $\alpha$ (fraction of residual norm)", fontsize=10)
    ax.set_ylabel("native-language response rate", fontsize=10)
    ax.set_title("Steering the flattening axis controls output language\n"
                 "(Llama-3.1-8B-Instruct, 60 untranslatables)", fontsize=11)
    ax.set_ylim(-0.03, 1.0)
    ax.axhline(base_rate, color="black", linewidth=0.6, alpha=0.4)
    ax.legend(fontsize=9, loc="upper left", framealpha=0.9)
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = os.path.join(RESULTS, "steering_dose_response.pdf")
    fig.savefig(out, bbox_inches="tight")
    print(f"baseline native rate = {base_rate:.2f}")
    for mode in STYLE:
        for a in alphas:
            if (mode, a) in by:
                r, n = native_rate(by[(mode, a)])
                print(f"  {mode:13s} a={a}: native={r:.2f} (n={n})")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
