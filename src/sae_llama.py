"""
SAE feature analysis on Llama-3.1-8B using Llama-Scope L15 SAE.

Mirrors the Gemma-Scope SAE analysis (sae.py) but on a core model in
our pipeline, closing the "mechanisms tested on non-overlapping models"
gap flagged in review. Uses Llama-3.1-8B rather than Llama-3-8B because
Llama-Scope SAEs are trained on 3.1; Δ_L results on 3.1 are compared
to confirm the pattern replicates.

Three analyses:

  A. L0 norm comparison
     Untranslatables activate fewer SAE features (lower L0 = sparser)?
     Replicates the Gemma-Scope finding on a core pipeline model.

  B. Jaccard similarity (within-group feature overlap)
     Untranslatables show higher within-group feature overlap (they converge
     on a shared sparse English-like feature set)?
     Replicates the Gemma-Scope finding.

  C. Differential feature analysis + Neuronpedia labeling
     Identify which features fire more for untranslatables vs. controls
     (Mann-Whitney U test, BH FDR corrected). Query Neuronpedia for
     feature descriptions. Do the top differential features carry
     semantically English-anchored content?

SAE: Llama-Scope L15R-8x (fnlp/Llama3_1-8B-Base-LXR-8x, layer 15,
     32K features, JumpReLU). Loaded via SAELens.
Layer 15 rationale: mid-network; Δ_L is still significant in 3.1
     at this layer; SAE features at middle layers are more interpretable
     and better labeled on Neuronpedia than early layers.

Requires: results/embeddings_meta-llama_Llama-3.1-8B.npz (from
          extract_embeddings.py --model llama31)

Outputs:
  results/sae_llama_features.csv   — per word: L0, top feature indices
  results/sae_llama_differential.csv — top differential features with
                                       Neuronpedia labels
  results/sae_llama.png            — L0 + Jaccard distributions, plus
                                     top feature label cloud

Usage:
    python src/sae_llama.py [--layer 15] [--top-k 20] [--n-diff 50]
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from itertools import combinations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR    = "data"
RESULTS_DIR = "results"

LLAMA31_SAFE    = "meta-llama_Llama-3.1-8B"
SAE_RELEASE     = "llama_scope_lxr_8x"
NEURONPEDIA_BASE = "https://www.neuronpedia.org/api/feature/llama3.1-8b"

TARGET_LAYER = 15   # 0-indexed; blocks.15.hook_resid_post


def load_words():
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        return [r for r in csv.DictReader(f)
                if r["category"] in ("untranslatable", "control")]


def load_npz_activations(layer_idx):
    """
    Load pre-computed residual stream activations from the NPZ file.
    Returns {(word, lang): activation_vector (4096,)}
    layer_idx is 0-indexed (layer 15 = index 15).
    """
    path = os.path.join(RESULTS_DIR, f"embeddings_{LLAMA31_SAFE}.npz")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found.")
        print("Run: python src/extract_embeddings.py --model llama31")
        sys.exit(1)

    npz = np.load(path)
    out = {}
    for key in npz.keys():
        if "__" not in key:
            continue
        word, lang = key.split("__", 1)
        arr = npz[key]          # (num_layers, hidden_dim)
        if layer_idx < arr.shape[0]:
            out[(word, lang)] = arr[layer_idx].astype(np.float32)
    return out


def load_sae(layer_idx, device):
    """
    Load Llama-Scope SAE directly from cached files, bypassing SAELens's
    force_download issue in offline mode.

    Returns a dict with weights and config needed for encoding.
    """
    import json
    import torch
    import safetensors.torch as st
    from huggingface_hub import hf_hub_download

    repo_id   = "fnlp/Llama3_1-8B-Base-LXR-8x"
    layer_dir = f"Llama3_1-8B-Base-L{layer_idx}R-8x"

    print(f"Loading SAE for layer {layer_idx} from cache ...")
    hp_path  = hf_hub_download(repo_id, f"{layer_dir}/hyperparams.json")
    st_path  = hf_hub_download(repo_id, f"{layer_dir}/checkpoints/final.safetensors")

    with open(hp_path) as f:
        hp = json.load(f)

    tensors = st.load_file(st_path, device=device)
    W_enc = tensors["encoder.weight"].to(torch.float32)  # (d_sae, d_model)
    b_enc = tensors["encoder.bias"].to(torch.float32)    # (d_sae,)

    threshold   = float(hp["jump_relu_threshold"])
    norm_factor = float(hp["dataset_average_activation_norm"]["in"])
    neuronpedia_layer = f"{layer_idx}-llamascope-res-32k"

    print(f"  d_sae={W_enc.shape[0]}  threshold={threshold:.5f}  "
          f"norm_factor={norm_factor:.4f}")

    return {
        "W_enc":      W_enc,
        "b_enc":      b_enc,
        "threshold":  threshold,
        "norm_factor":norm_factor,
        "neuronpedia_layer": neuronpedia_layer,
    }


def get_feature_activations(sae, activation_vec, device):
    """
    Run a residual stream activation through the SAE (JumpReLU, dataset-wise norm).
    Returns sparse feature activations as numpy array (d_sae,).
    """
    import torch

    x = torch.tensor(activation_vec, dtype=torch.float32, device=device)
    # Llama-Scope 'dataset-wise' normalization: scale so the dataset-average norm
    # maps to sqrt(d_model). (x / dataset_avg_norm) * sqrt(d_model).
    d_model = sae["W_enc"].shape[1]
    x_norm = x / sae["norm_factor"] * (d_model ** 0.5)
    # JumpReLU: pre_act * (pre_act > threshold)
    pre_act = x_norm @ sae["W_enc"].T + sae["b_enc"]
    acts    = pre_act * (pre_act > sae["threshold"]).float()
    return acts.cpu().numpy()


def jaccard(set_a, set_b):
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    return len(set_a & set_b) / len(union) if union else 0.0


def fetch_neuronpedia_label(feature_idx, source_id, delay=0.15):
    """
    Query Neuronpedia API for a feature's description.
    Returns (description, pos_tokens) or (None, None) on failure.
    """
    import urllib.request
    url = f"{NEURONPEDIA_BASE}/{source_id}/{feature_idx}"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=6) as r:
            data = json.loads(r.read())
        explanations = data.get("explanations", [])
        description = explanations[0].get("description", "") if explanations else ""
        pos_tokens = data.get("pos_str", [])[:5]
        time.sleep(delay)
        return description, pos_tokens
    except Exception:
        time.sleep(delay)
        return None, None


def run(layer_idx, top_k, n_diff):
    from scipy import stats as scipy_stats

    words = load_words()
    print(f"Loading activations at layer {layer_idx} ...")
    activations = load_npz_activations(layer_idx)
    print(f"  Loaded {len(activations)} word activations")

    # Set up device and SAE
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"

    sae = load_sae(layer_idx, device)
    source_id = sae["neuronpedia_layer"]
    print(f"  Neuronpedia source: llama3.1-8b/{source_id}")

    # Run each word through the SAE
    word_rows = []
    feature_acts_by_cat = defaultdict(list)   # category → list of activation arrays

    print(f"\nProcessing {len(words)} words through SAE ...")
    for i, w in enumerate(words):
        key = (w["word"], w["lang"])
        act = activations.get(key)
        if act is None:
            continue

        feat_acts = get_feature_activations(sae, act, device)
        active_idx = set(np.where(feat_acts > 0)[0].tolist())
        l0 = len(active_idx)
        top_feats = sorted(active_idx,
                           key=lambda idx: feat_acts[idx],
                           reverse=True)[:top_k]

        word_rows.append({
            "word":     w["word"],
            "lang":     w["lang"],
            "anchor":   w["anchor"],
            "category": w["category"],
            "l0":       l0,
            "top_features": top_feats,
            "feat_acts": feat_acts,
        })
        feature_acts_by_cat[w["category"]].append(feat_acts)

        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(words)} done")

    print(f"\n  Processed {len(word_rows)} words")

    # ── A. L0 norm comparison ────────────────────────────────────────────────
    untr_l0 = [r["l0"] for r in word_rows if r["category"] == "untranslatable"]
    ctrl_l0  = [r["l0"] for r in word_rows if r["category"] == "control"]

    print(f"\n{'='*60}")
    print(f"SAE analysis at L{layer_idx+1} (Llama-3.1-8B, Llama-Scope {source_id}):")
    print(f"\nA. L0 norm (feature sparsity):")
    print(f"  untranslatable (n={len(untr_l0)}): mean={np.mean(untr_l0):.1f}  "
          f"std={np.std(untr_l0):.1f}")
    print(f"  control        (n={len(ctrl_l0)}):  mean={np.mean(ctrl_l0):.1f}  "
          f"std={np.std(ctrl_l0):.1f}")
    t_l0, p_l0 = scipy_stats.ttest_ind(untr_l0, ctrl_l0)
    d_l0 = (np.mean(untr_l0) - np.mean(ctrl_l0)) / (
        np.std(untr_l0 + ctrl_l0, ddof=1) + 1e-10)
    print(f"  t={t_l0:.3f}  p={p_l0:.4f}  Cohen's d={d_l0:.3f}")
    if p_l0 < 0.05 and d_l0 < 0:
        print("  → Untranslatables are sparser (fewer active features).")
        print("    Replicates Gemma-Scope finding on a core pipeline model.")
    elif p_l0 < 0.05 and d_l0 > 0:
        print("  → Controls are sparser.")
    else:
        print("  → No significant L0 difference.")

    # ── B. Jaccard similarity ────────────────────────────────────────────────
    def mean_jaccard(rows_cat):
        feat_sets = [set(r["top_features"]) for r in rows_cat]
        jacs = []
        for a, b in combinations(range(len(feat_sets)), 2):
            jacs.append(jaccard(feat_sets[a], feat_sets[b]))
        return float(np.mean(jacs)) if jacs else 0.0

    untr_rows = [r for r in word_rows if r["category"] == "untranslatable"]
    ctrl_rows = [r for r in word_rows if r["category"] == "control"]

    untr_jac = mean_jaccard(untr_rows)
    ctrl_jac  = mean_jaccard(ctrl_rows)

    print(f"\nB. Within-group Jaccard (top-{top_k} features):")
    print(f"  untranslatable: {untr_jac:.4f}")
    print(f"  control:        {ctrl_jac:.4f}")
    if untr_jac > ctrl_jac:
        print("  → Untranslatables show higher feature overlap (convergent feature use).")
    else:
        print("  → Controls show higher feature overlap.")

    # ── C. Differential features + Neuronpedia labeling ─────────────────────
    print(f"\nC. Differential features (Mann-Whitney U, BH FDR):")

    n_features = sae["W_enc"].shape[0]  # W_enc is (d_sae, d_model)
    untr_acts = np.array(feature_acts_by_cat["untranslatable"])
    ctrl_acts  = np.array(feature_acts_by_cat["control"])

    if untr_acts.shape[0] < 3 or ctrl_acts.shape[0] < 3:
        print("  Too few words for differential analysis.")
        diff_rows = []
    else:
        # Test each feature
        p_vals = np.ones(n_features)
        u_stats = np.zeros(n_features)
        for j in range(n_features):
            u, p = scipy_stats.mannwhitneyu(
                untr_acts[:, j], ctrl_acts[:, j],
                alternative="two-sided"
            )
            p_vals[j] = p
            u_stats[j] = u

        # BH FDR correction
        order   = np.argsort(p_vals)
        n       = len(p_vals)
        ranked  = np.empty(n); ranked[order] = np.arange(1, n + 1)
        q_vals  = np.minimum(p_vals * n / ranked, 1.0)
        # Enforce monotonicity
        q_adj = np.minimum.accumulate(q_vals[order][::-1])[::-1]
        q_final = np.empty(n); q_final[order] = q_adj

        sig_features = np.where(q_final < 0.05)[0]
        print(f"  Significant features (q<0.05): {len(sig_features)}/{n_features}")

        # Mean activation difference
        mean_diff = untr_acts.mean(axis=0) - ctrl_acts.mean(axis=0)
        untr_higher = sig_features[mean_diff[sig_features] > 0]
        ctrl_higher  = sig_features[mean_diff[sig_features] < 0]
        print(f"  Higher in untranslatables: {len(untr_higher)}")
        print(f"  Higher in controls:        {len(ctrl_higher)}")

        # Top n_diff features by |mean_diff| among significant ones
        if len(sig_features) > 0:
            top_diff_idx = sig_features[
                np.argsort(-np.abs(mean_diff[sig_features]))
            ][:n_diff]
        else:
            # Fall back to top by raw p-value if nothing survives FDR
            top_diff_idx = np.argsort(p_vals)[:n_diff]
            print(f"  (No features survive FDR; showing top {n_diff} by p-value)")

        # Fetch Neuronpedia labels
        print(f"\n  Fetching Neuronpedia labels for top {len(top_diff_idx)} features ...")
        diff_rows = []
        for feat_idx in top_diff_idx:
            direction = "untr_higher" if mean_diff[feat_idx] > 0 else "ctrl_higher"
            desc, pos_tokens = fetch_neuronpedia_label(int(feat_idx), source_id)
            diff_rows.append({
                "feature_idx": int(feat_idx),
                "mean_diff":   round(float(mean_diff[feat_idx]), 6),
                "p_raw":       round(float(p_vals[feat_idx]), 6),
                "q_bh":        round(float(q_final[feat_idx]), 6),
                "direction":   direction,
                "description": desc or "",
                "pos_tokens":  ", ".join(pos_tokens) if pos_tokens else "",
            })
            if desc:
                print(f"    [{feat_idx:6d}] ({direction[:4]}) {desc[:80]}")

        # English-anchored features among untranslatable-higher
        untr_higher_desc = [r for r in diff_rows
                            if r["direction"] == "untr_higher" and r["description"]]
        print(f"\n  Top features higher in untranslatables with Neuronpedia labels:")
        for r in sorted(untr_higher_desc, key=lambda x: x["mean_diff"], reverse=True)[:10]:
            print(f"    [{r['feature_idx']:6d}] Δ={r['mean_diff']:+.3f}  {r['description'][:80]}")

    # ── Save ─────────────────────────────────────────────────────────────────
    save_word_csv(word_rows)
    save_diff_csv(diff_rows if diff_rows else [])
    save_plot(word_rows, untr_l0, ctrl_l0, untr_jac, ctrl_jac, diff_rows if diff_rows else [], top_k)
    print("\nSAE Llama-3.1 analysis complete.")


def save_word_csv(rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "sae_llama_features.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["word", "lang", "anchor", "category", "l0"])
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in ["word", "lang", "anchor", "category", "l0"]})
    print(f"\nSaved {path}")


def save_diff_csv(rows):
    if not rows:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "sae_llama_differential.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["feature_idx", "mean_diff", "p_raw", "q_bh",
                           "direction", "description", "pos_tokens"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def save_plot(rows, untr_l0, ctrl_l0, untr_jac, ctrl_jac, diff_rows, top_k):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = {"untranslatable": "crimson", "control": "steelblue"}

    # Panel 1: L0 distributions
    ax = axes[0]
    for cat, vals, color in [
        ("untranslatable", untr_l0, "crimson"),
        ("control",        ctrl_l0,  "steelblue"),
    ]:
        ax.hist(vals, bins=20, alpha=0.6, color=color,
                label=f"{cat} (μ={np.mean(vals):.0f})", density=True)
    ax.set_xlabel("L0 norm (number of active SAE features)")
    ax.set_ylabel("Density")
    ax.set_title(f"Feature sparsity — Llama-3.1-8B L{TARGET_LAYER+1}\n(Llama-Scope {TARGET_LAYER}-llamascope-res-32k)")
    ax.legend(fontsize=8)

    # Panel 2: Jaccard bar comparison
    ax2 = axes[1]
    ax2.bar(["Untranslatables", "Controls"], [untr_jac, ctrl_jac],
            color=["crimson", "steelblue"], alpha=0.8, width=0.4)
    ax2.set_ylabel(f"Mean pairwise Jaccard (top-{top_k} features)")
    ax2.set_title("Within-group feature overlap\n(higher = more convergent feature use)")
    ax2.set_ylim(0, max(untr_jac, ctrl_jac) * 1.3)
    for i, (label, val) in enumerate([("Untr", untr_jac), ("Ctrl", ctrl_jac)]):
        ax2.text(i, val + 0.001, f"{val:.4f}", ha="center", fontsize=9)

    # Panel 3: Top differential features (untranslatable-higher)
    ax3 = axes[2]
    untr_higher = [r for r in diff_rows if r["direction"] == "untr_higher" and r["description"]][:12]
    if untr_higher:
        labels = [r["description"][:40] + "..." if len(r["description"]) > 40
                  else r["description"] for r in untr_higher]
        vals   = [r["mean_diff"] for r in untr_higher]
        y_pos  = range(len(labels))
        ax3.barh(list(y_pos), vals, color="crimson", alpha=0.8)
        ax3.set_yticks(list(y_pos))
        ax3.set_yticklabels(labels, fontsize=7)
        ax3.invert_yaxis()
        ax3.axvline(0, color="black", linewidth=0.7)
        ax3.set_xlabel("Mean activation difference (untr − ctrl)")
        ax3.set_title("Top Neuronpedia-labeled features\nhigher in untranslatables")
    else:
        ax3.text(0.5, 0.5, "No labeled differential features",
                 ha="center", va="center", transform=ax3.transAxes)
        ax3.set_title("Differential features (Neuronpedia)")

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "sae_llama.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=TARGET_LAYER,
                        help="0-indexed layer for SAE analysis (default: 15)")
    parser.add_argument("--top-k",  type=int, default=20,
                        help="Top-k features for Jaccard (default: 20)")
    parser.add_argument("--n-diff", type=int, default=50,
                        help="Top-N differential features to label (default: 50)")
    args = parser.parse_args()

    run(args.layer, args.top_k, args.n_diff)


if __name__ == "__main__":
    main()
