"""
Language-mean-centered English-anchor distance.

Raw cosine distance between hidden states is dominated by language identity.
Here each native word embedding has its language's mean (leave-one-out, over all
words of that language) subtracted, and each English anchor has the mean English
anchor embedding (leave-one-out) subtracted, before computing 1 - cos.
English-control words are centered with the English anchor mean.

Languages with fewer than MIN_OTHER other words are skipped (mean too noisy).

Reads:  results/embeddings_{safe}.npz, results/embeddings_anchors_{safe}.npz, data/words.csv
Writes: results/d_en_centered_{safe}.csv  (same schema as d_en_{safe}.csv)

Usage: python src/centered_den.py --model meta-llama_Llama-3.1-8B
"""
import argparse
import csv
import os

import numpy as np

MIN_OTHER = 5


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    safe = ap.parse_args().model
    W = {(r["word"], r["lang"]): r for r in csv.DictReader(open("data/words.csv", encoding="utf-8"))}
    z = np.load(f"results/embeddings_{safe}.npz")
    za = np.load(f"results/embeddings_anchors_{safe}.npz")

    emb = {}
    for k in z.keys():
        w, lg = k.split("__", 1)
        if (w, lg) in W:
            emb[(w, lg)] = z[k].astype(np.float32)          # (L, d)
    anc = {a: za[a].astype(np.float32) for a in za.keys()}
    A = np.stack(list(anc.values()))                       # (nA, L, d)
    a_sum, nA = A.sum(0), len(anc)

    by_lang = {}
    for (w, lg), e in emb.items():
        by_lang.setdefault(lg, []).append((w, e))
    lang_sum = {lg: np.stack([e for _, e in v]).sum(0) for lg, v in by_lang.items()}

    rows, skipped = [], set()
    for (w, lg), e in emb.items():
        r = W[(w, lg)]
        a = r["anchor"]
        if a not in anc:
            continue
        a_mu = (a_sum - anc[a]) / (nA - 1)                 # LOO English mean
        if lg == "en":
            mu = a_mu
        else:
            n_other = len(by_lang[lg]) - 1
            if n_other < MIN_OTHER:
                skipped.add(lg)
                continue
            mu = (lang_sum[lg] - e) / n_other              # LOO language mean
        x, y = unit(e - mu), unit(anc[a] - a_mu)
        d = 1.0 - (x * y).sum(-1)                           # (L,)
        for L, v in enumerate(d, 1):
            rows.append({"word": w, "lang": lg, "anchor": a, "category": r["category"],
                         "model": safe, "layer": L, "d_en": round(float(v), 6)})
    out = f"results/d_en_centered_{safe}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"{safe}: wrote {out} ({len(rows)} rows); skipped languages (<{MIN_OTHER} other words): {sorted(skipped)}")


if __name__ == "__main__":
    main()
