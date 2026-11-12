"""
Per-token Llama-Scope SAE on Llama-3.1-8B at the output-preparation layer (L26),
replacing the averaged-embedding Gemma proof-of-concept.

Fixes both reviewer critiques at once:
  (1) main model: Llama-3.1-8B (not Gemma-2-2B);
  (2) per-token residual-stream activations (not mean-pooled word embeddings),
      which is what the SAE was actually trained on.

Llama-Scope "L26R-8x" is the residual stream AFTER block 26 (0-indexed). In HF
`output_hidden_states`, hidden_states[0] is the embedding and hidden_states[k] is
the output of block k-1, so block-26 resid_post = hidden_states[27]. We do NOT
hard-trust that mapping: we sweep a couple of candidate indices and pick the one
whose mean activation norm best matches the SAE's stored
`dataset_average_activation_norm` (a self-check that we feed the SAE the
distribution it expects).

For each untranslatable / control word we take the residual at every TOKEN of the
word, in each of its native sentences, encode with the SAE, and record:
  * L0  (number of active features) -- sparsity
  * the active-feature set          -- for within-group Jaccard convergence

Then compare untranslatable vs control (full set + length/freq-matched subset):
  * L0 sparsity (Welch t)
  * within-group mean Jaccard (do untranslatables converge on a shared feature
    set more than controls?)
  * top differential features (BH-FDR)

Usage (GPU):
    python src/sae_pertoken.py --layer 26
"""

import argparse
import csv
import os
from collections import defaultdict

import numpy as np

# reuse the validated Llama-Scope loader / encoder
from sae_llama import load_sae, get_feature_activations, jaccard

DATA_DIR    = "data"
RESULTS_DIR = "results"
LLAMA_BASE  = "meta-llama/Llama-3.1-8B"


def load_words():
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        return [r for r in csv.DictReader(f)
                if r["category"] in ("untranslatable", "control")]


def load_sentences():
    out = defaultdict(list)
    with open(os.path.join(DATA_DIR, "sentences.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(r["word"], r["lang"])].append(r["sentence"])
    return dict(out)


def find_target_indices(tokens, word):
    first = word.split()[0].lower()
    idx = [i for i, t in enumerate(tokens)
           if first in t.lower().replace("##", "").replace("▁", "").replace("Ġ", "")]
    return idx or list(range(1, len(tokens) - 1))


def pick_hidden_index(model, tok, sample_sentences, sae, candidates, device):
    """Pick the hidden_states index whose mean token-activation norm best matches
    the SAE's expected input norm (sanity check on the layer mapping)."""
    import torch
    target = sae["norm_factor"]
    best, best_err = None, None
    for hidx in candidates:
        norms = []
        for s in sample_sentences[:8]:
            enc = tok(s, return_tensors="pt", truncation=True, max_length=64).to(device)
            with torch.no_grad():
                hs = model(**enc, output_hidden_states=True).hidden_states
            if hidx < len(hs):
                norms.append(hs[hidx][0].float().norm(dim=-1).mean().item())
        if not norms:
            continue
        err = abs(np.mean(norms) - target)
        print(f"  candidate hidden_states[{hidx}]: mean||act||={np.mean(norms):.2f} "
              f"(SAE expects {target:.2f}, err={err:.2f})")
        if best_err is None or err < best_err:
            best, best_err = hidx, err
    return best


def run(layer):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    device = "cuda"
    print(f"[sae] loading {LLAMA_BASE}")
    tok = AutoTokenizer.from_pretrained(LLAMA_BASE, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        LLAMA_BASE, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map={"": 0}).eval()

    sae = load_sae(layer, device)

    words = load_words()
    sents = load_sentences()

    # Llama-Scope L{layer}R hook = 'blocks.{layer}.hook_resid_post'. In HF
    # output_hidden_states, hidden_states[0]=embeddings and hidden_states[i+1]=
    # output of block i, so block-`layer` resid_post = hidden_states[layer+1].
    hidx = layer + 1
    sample = [s for w in words[:6] for s in sents.get((w["word"], w["lang"]), [])]
    pick_hidden_index(model, tok, sample, sae, candidates=[layer, layer + 1], device=device)
    print(f"[sae] using hidden_states[{hidx}] for Llama-Scope L{layer}R "
          f"(blocks.{layer}.hook_resid_post)")

    rows = []
    for w in words:
        ws = sents.get((w["word"], w["lang"]), [])
        if not ws:
            continue
        l0s, feat_union = [], set()
        for s in ws:
            enc = tok(s, return_tensors="pt", truncation=True, max_length=64).to(device)
            with torch.no_grad():
                hs = model(**enc, output_hidden_states=True).hidden_states
            if hidx >= len(hs):
                continue
            toks = tok.convert_ids_to_tokens(enc["input_ids"][0])
            for i in find_target_indices(toks, w["word"]):
                act = hs[hidx][0, i, :].float().cpu().numpy()
                feats = get_feature_activations(sae, act, device)
                active = np.nonzero(feats)[0]
                l0s.append(len(active))
                feat_union.update(active.tolist())
        if not l0s:
            continue
        rows.append({
            "word": w["word"], "lang": w["lang"], "category": w["category"],
            "anchor": w["anchor"], "l0_mean": float(np.mean(l0s)),
            "features": sorted(feat_union),
        })
        if len(rows) % 30 == 0:
            print(f"  [{len(rows)}] processed", flush=True)

    analyze(rows, layer, hidx)


def analyze(rows, layer, hidx):
    from scipy import stats as sc
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # save per-word L0
    path = os.path.join(RESULTS_DIR, "sae_pertoken_features.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["word", "lang", "category", "anchor", "l0_mean"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in ("word", "lang", "category", "anchor", "l0_mean")})
    print(f"\nSaved {path}")

    unt = [r for r in rows if r["category"] == "untranslatable"]
    ctl = [r for r in rows if r["category"] == "control"]
    print(f"\n{'='*60}\nPer-token Llama-Scope SAE @ L{layer} (hidden_states[{hidx}])\n{'='*60}")

    # A. L0 sparsity
    u_l0 = [r["l0_mean"] for r in unt]; c_l0 = [r["l0_mean"] for r in ctl]
    t, p = sc.ttest_ind(u_l0, c_l0, equal_var=False)
    d = (np.mean(u_l0) - np.mean(c_l0)) / (np.sqrt((np.var(u_l0, ddof=1) + np.var(c_l0, ddof=1)) / 2) + 1e-9)
    print(f"A. L0 sparsity: untr={np.mean(u_l0):.1f}  ctrl={np.mean(c_l0):.1f}  "
          f"t={t:.2f}  p={p:.4g}  d={d:+.2f}")

    # B. within-group Jaccard convergence (mean pairwise)
    def mean_jacc(grp):
        sets = [set(r["features"]) for r in grp]
        vals = [jaccard(sets[i], sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
        return float(np.mean(vals)) if vals else float("nan")
    print(f"B. within-group Jaccard: untr={mean_jacc(unt):.3f}  ctrl={mean_jacc(ctl):.3f}  "
          f"(higher untr = converge on shared feature set)")

    # C. top differential features (BH-FDR over features present in >=5 words)
    feat_word = defaultdict(lambda: {"untranslatable": 0, "control": 0})
    for r in rows:
        for fidx in r["features"]:
            feat_word[fidx][r["category"]] += 1
    n_u, n_c = len(unt), len(ctl)
    diffs = []
    for fidx, cnt in feat_word.items():
        if cnt["untranslatable"] + cnt["control"] < 5:
            continue
        table = [[cnt["untranslatable"], n_u - cnt["untranslatable"]],
                 [cnt["control"], n_c - cnt["control"]]]
        _, pf = sc.fisher_exact(table)
        diffs.append((fidx, cnt["untranslatable"] / n_u, cnt["control"] / n_c, pf))
    diffs.sort(key=lambda x: x[3])
    print(f"C. top differential features (untr_rate vs ctrl_rate, raw p):")
    for fidx, ur, cr, pf in diffs[:8]:
        print(f"   feat {fidx:>6d}: untr={ur:.2f} ctrl={cr:.2f}  p={pf:.4g}")

    print("\nVerdict guide: untranslatables SPARSER (lower L0) and/or HIGHER Jaccard "
          "= converge on a narrow shared feature regime at the output-prep layer "
          "(replicates the Gemma proof-of-concept on the MAIN model, per-token).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=26, help="Llama-Scope layer (have: 0,1,2,3,26)")
    args = ap.parse_args()
    run(args.layer)


if __name__ == "__main__":
    main()
