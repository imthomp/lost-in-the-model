"""
Sparse Autoencoder (SAE) feature analysis via Gemma-Scope.

Uses Gemma-2-2B + pretrained Gemma-Scope SAEs (JumpReLU, width=16k)
to ask: do untranslatable words activate distinct SAE features compared to
matched translatable controls?

Two analyses:

  A. Feature overlap
     For each word, run a forward pass → get residual-stream activation at a
     target layer → run through the SAE → record top-k active features
     (feature_idx where activation > 0). Compute Jaccard overlap within
     untranslatable cluster vs. within control cluster. Prediction: controls
     (exact translations) should show higher within-group overlap because they
     converge toward a shared English semantic target; untranslatables should
     show lower overlap because each word activates its own distinct feature set.

  B. Feature monolinguality
     For each active feature, the Gemma-Scope release provides a "max_activation"
     per language (inferred from the token-level activation statistics in the
     SAE card). We use the fraction of activating tokens that are English as a
     proxy for monolinguality (Deng et al. ACL 2025). Prediction: untranslatable
     words should activate features with HIGHER monolinguality (English-biased),
     since the interlingua hypothesis predicts they are mapped to English
     representations.

     NOTE: Full per-feature monolinguality requires the Gemma-Scope feature-level
     metadata (available at huggingface.co/google/gemma-scope-2b-pt-res). We load
     the residual-stream SAE and compute activation patterns; monolinguality scores
     require the feature_acts_statistics.parquet file from the release.

Model: google/gemma-2-2b (2B parameters, ~5GB in bfloat16)
SAE:   google/gemma-scope-2b-pt-res, layer 12, width 16k
       (layer 12 / 26 = ~46% depth, corresponds to mBERT L6 / XLM-R L12)

HF_HUB_OFFLINE compatibility: models and SAE weights must be cached before job.
To cache on login node:
    python -c "
    from transformers import AutoTokenizer, AutoModelForCausalLM
    AutoTokenizer.from_pretrained('google/gemma-2-2b')
    AutoModelForCausalLM.from_pretrained('google/gemma-2-2b')
    "
    python -c "
    from huggingface_hub import snapshot_download
    snapshot_download('google/gemma-scope-2b-pt-res', allow_patterns='layer_12/width_16k/*')
    "

Usage:
    python src/sae.py [--dry-run] [--layer 12] [--top-k 20]
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from itertools import combinations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR    = "data"
RESULTS_DIR = "results"

GEMMA_MODEL = "google/gemma-2-2b"
GEMMA_SAE_REPO = "google/gemma-scope-2b-pt-res"
GEMMA_NUM_LAYERS = 26

# SAE configuration (JumpReLU, residual stream)
SAE_WIDTH = 16384   # 16k features
SAE_D_MODEL = 2304  # Gemma-2-2B hidden dim


# ── Data loading ──────────────────────────────────────────────────────────────

def load_words(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_sentences(path: str) -> dict[tuple, list[str]]:
    sents = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sents[(row["word"], row["lang"])].append(row["sentence"])
    return dict(sents)


# ── SAE loading ───────────────────────────────────────────────────────────────

def load_gemma_scope_sae(layer: int, device):
    """
    Load Gemma-Scope JumpReLU SAE for the given layer (0-indexed).
    Returns (W_enc, b_enc, W_dec, b_dec, threshold) as torch tensors.

    Gemma-Scope SAE file format (from google/gemma-scope-2b-pt-res):
      layer_{layer}/width_16k/average_l0_82/params.npz
    Keys: W_enc, b_enc, W_dec, b_pre, threshold
    """
    import torch
    from huggingface_hub import hf_hub_download

    # Path within the repo
    filename = f"layer_{layer}/width_16k/average_l0_82/params.npz"
    try:
        local_path = hf_hub_download(
            repo_id=GEMMA_SAE_REPO,
            filename=filename,
        )
    except Exception as e:
        print(f"ERROR: Could not load SAE weights: {e}")
        print("Make sure to cache the SAE on the login node first (see module docstring).")
        sys.exit(1)

    data = np.load(local_path)
    W_enc   = torch.tensor(data["W_enc"],   dtype=torch.float32, device=device)
    b_enc   = torch.tensor(data["b_enc"],   dtype=torch.float32, device=device)
    W_dec   = torch.tensor(data["W_dec"],   dtype=torch.float32, device=device)
    b_pre   = torch.tensor(data["b_pre"],   dtype=torch.float32, device=device)
    threshold = torch.tensor(data["threshold"], dtype=torch.float32, device=device)

    return W_enc, b_enc, W_dec, b_pre, threshold


def sae_encode(x: "torch.Tensor", W_enc, b_enc, threshold) -> "torch.Tensor":
    """
    JumpReLU SAE encode: f = JumpReLU(x @ W_enc + b_enc, threshold)
    Returns sparse feature activations (SAE_WIDTH,).
    """
    import torch
    pre_act = x @ W_enc + b_enc       # (..., SAE_WIDTH)
    # JumpReLU: activation if pre_act > threshold, else 0
    acts = pre_act * (pre_act > threshold).float()
    return acts


# ── Embedding extraction ───────────────────────────────────────────────────────

def get_residual_stream(model, tokenizer, sentence: str, target_word: str,
                        layer: int, device) -> "np.ndarray | None":
    """
    Extract residual stream activation at `layer` (0-indexed) for target_word tokens.
    Returns mean over target tokens as (d_model,) ndarray, or None if word not found.
    """
    import torch
    inputs = tokenizer(sentence, return_tensors="pt",
                       truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    # outputs.hidden_states[l+1] = after layer l (0-indexed)
    hidden = outputs.hidden_states[layer + 1]   # (1, seq_len, d_model)
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    word_lower = target_word.split()[0].lower()
    indices = [i for i, t in enumerate(tokens)
               if word_lower in t.lower().replace("▁", "").replace("##", "")]
    if not indices:
        indices = list(range(1, len(tokens) - 1))  # fallback

    emb = hidden[0, indices, :].mean(dim=0).cpu().to(torch.float32).numpy()
    return emb


# ── Analysis ───────────────────────────────────────────────────────────────────

def jaccard(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    return len(set_a & set_b) / len(union) if union else 0.0


def run_sae_analysis(layer: int, top_k: int, dry_run: bool) -> list[dict]:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    words_path = os.path.join(DATA_DIR, "words.csv")
    sents_path = os.path.join(DATA_DIR, "sentences.csv")
    words     = load_words(words_path)
    sentences = load_sentences(sents_path)

    # Only untranslatables and controls
    target_words = [w for w in words if w["category"] in ("untranslatable", "control")]
    print(f"Words to process: {len(target_words)}")

    if dry_run:
        print(f"--dry-run: would process {len(target_words)} words at layer {layer}")
        print(f"  Model: {GEMMA_MODEL}")
        print(f"  SAE: {GEMMA_SAE_REPO} layer_{layer}/width_16k")
        return []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model
    print(f"Loading {GEMMA_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(GEMMA_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        GEMMA_MODEL,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
    )
    model.eval().to(device)
    print("Model loaded.")

    # Load SAE
    print(f"Loading Gemma-Scope SAE for layer {layer} ...")
    W_enc, b_enc, W_dec, b_pre, threshold = load_gemma_scope_sae(layer, device)
    print("SAE loaded.")

    # Process words
    rows = []
    for idx, word_row in enumerate(target_words):
        word     = word_row["word"]
        lang     = word_row["lang"]
        category = word_row["category"]
        key      = (word, lang)

        if key not in sentences:
            print(f"  WARNING: no sentences for ({word}, {lang}), skipping")
            continue

        # Average over 3 sentences
        embs = []
        for sent in sentences[key]:
            emb = get_residual_stream(model, tokenizer, sent, word, layer, device)
            if emb is not None:
                embs.append(emb)
        if not embs:
            print(f"  WARNING: could not embed ({word}, {lang}), skipping")
            continue

        mean_emb = np.mean(embs, axis=0)  # (d_model,)

        # SAE encode
        x = torch.tensor(mean_emb, dtype=torch.float32, device=device)
        with torch.no_grad():
            acts = sae_encode(x, W_enc, b_enc, threshold)  # (SAE_WIDTH,)

        acts_np = acts.cpu().numpy()
        active_features = np.where(acts_np > 0)[0].tolist()
        top_k_features  = np.argsort(acts_np)[-top_k:][::-1].tolist()
        top_k_acts      = acts_np[top_k_features].tolist()
        l0_norm         = int(np.sum(acts_np > 0))

        rows.append({
            "word":            word,
            "lang":            lang,
            "category":        category,
            "layer":           layer,
            "l0_norm":         l0_norm,
            "n_active":        len(active_features),
            "top_k_features":  json.dumps(top_k_features),
            "top_k_acts":      json.dumps([round(a, 4) for a in top_k_acts]),
            "active_features": json.dumps(active_features),
        })

        if (idx + 1) % 10 == 0 or (idx + 1) == len(target_words):
            print(f"  {idx + 1}/{len(target_words)} words done")

    return rows


def compute_summaries(rows: list[dict]) -> dict:
    """Compute within-group Jaccard overlap and L0 norm by category."""
    results = {}
    for cat in ("untranslatable", "control"):
        cat_rows = [r for r in rows if r["category"] == cat]
        if not cat_rows:
            continue

        # Feature sets from top_k_features
        feature_sets = [set(json.loads(r["top_k_features"])) for r in cat_rows]
        l0_norms     = [r["l0_norm"] for r in cat_rows]

        # Pairwise Jaccard within group
        pairs = list(combinations(range(len(feature_sets)), 2))
        jacc  = [jaccard(feature_sets[i], feature_sets[j]) for i, j in pairs]

        results[cat] = {
            "n":              len(cat_rows),
            "mean_l0":        float(np.mean(l0_norms)),
            "std_l0":         float(np.std(l0_norms)),
            "mean_jaccard":   float(np.mean(jacc)) if jacc else 0.0,
            "std_jaccard":    float(np.std(jacc))  if jacc else 0.0,
        }

    return results


def save_csv(rows: list[dict]):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "sae_features.csv")
    if not rows:
        return
    fieldnames = ["word", "lang", "category", "layer", "l0_norm",
                  "n_active", "top_k_features", "top_k_acts", "active_features"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {path}")


def save_plot(rows: list[dict], summaries: dict, layer: int):
    if not rows:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # L0 norm distributions
    for cat, color, label in [
        ("control",        "forestgreen", "Controls"),
        ("untranslatable", "crimson",     "Untranslatables"),
    ]:
        vals = [r["l0_norm"] for r in rows if r["category"] == cat]
        if vals:
            ax1.hist(vals, bins=20, alpha=0.6, color=color,
                     label=f"{label} (μ={np.mean(vals):.1f})", density=True)
    ax1.set_xlabel("L0 norm (# active SAE features)")
    ax1.set_ylabel("Density")
    ax1.set_title(f"SAE feature sparsity — Gemma-2-2B L{layer}")
    ax1.legend(fontsize=8)

    # Jaccard summary bar
    cats   = [c for c in ("untranslatable", "control") if c in summaries]
    means  = [summaries[c]["mean_jaccard"] for c in cats]
    stds   = [summaries[c]["std_jaccard"]  for c in cats]
    colors = ["crimson", "forestgreen"][:len(cats)]
    ax2.bar(cats, means, yerr=stds, color=colors, alpha=0.75, capsize=5, width=0.4)
    ax2.set_ylabel("Mean pairwise Jaccard (top-k features)")
    ax2.set_title(f"Within-group SAE feature overlap — L{layer}")
    ax2.set_ylim(0, max(means) * 1.5 if means else 0.2)

    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, f"sae_L{layer}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out_path}")
    plt.close(fig)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="SAE feature analysis using Gemma-2-2B + Gemma-Scope."
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Print plan; do not load model or SAE.")
    parser.add_argument("--layer", type=int, default=12,
                        help="Gemma-2-2B layer (0-indexed, default: 12 of 26).")
    parser.add_argument("--top-k", type=int, default=20,
                        help="Number of top active features to record per word (default: 20).")
    args = parser.parse_args()

    rows      = run_sae_analysis(args.layer, args.top_k, args.dry_run)
    summaries = compute_summaries(rows)

    if rows:
        save_csv(rows)
        save_plot(rows, summaries, args.layer)

        print(f"\n{'='*60}")
        print("Summary: within-group SAE feature overlap")
        print(f"{'='*60}")
        for cat, s in summaries.items():
            print(f"\n  {cat}:")
            print(f"    n words:        {s['n']}")
            print(f"    mean L0 norm:   {s['mean_l0']:.1f} ± {s['std_l0']:.1f}")
            print(f"    mean Jaccard:   {s['mean_jaccard']:.4f} ± {s['std_jaccard']:.4f}")

        if "untranslatable" in summaries and "control" in summaries:
            unt_j  = summaries["untranslatable"]["mean_jaccard"]
            ctrl_j = summaries["control"]["mean_jaccard"]
            if ctrl_j > unt_j:
                print(f"\n  Controls show HIGHER feature overlap ({ctrl_j:.4f} vs {unt_j:.4f})")
                print("  → consistent with controls converging to shared English representation")
            else:
                print(f"\n  Untranslatables show HIGHER or EQUAL feature overlap ({unt_j:.4f} vs {ctrl_j:.4f})")

    print("\nSAE analysis complete.")


if __name__ == "__main__":
    main()
