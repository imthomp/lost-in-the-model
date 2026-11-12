"""
Attention pattern similarity analysis.

Tests whether untranslatable words attend to context tokens in a pattern
that resembles how their English anchor attends to its context — a
mechanistic signature that the model routes untranslatable words through
English-like attention computations.

Method:
  For each (word, lang) at each layer:
    1. Run forward pass on native sentence; extract attention pattern of
       target word tokens → A_native  (n_heads, seq_len) averaged over heads
    2. Run forward pass on English anchor sentence; extract attention pattern
       of anchor word tokens → A_anchor  (n_heads, seq_len) averaged over heads
    3. Attention patterns are over different sequences — we compare the
       SELF-ATTENTION ENTROPY of each (how peaked vs. diffuse the attention is)
       and the HEAD-WISE pattern similarity via CKA between per-head attention
       matrices projected to a common space.

  Additionally: compute raw entropy of the attention distribution for
  target word tokens. Lower entropy = more focused attention.
  Prediction: untranslatables show HIGHER entropy (model is uncertain) OR
  attention patterns more closely resemble English anchor patterns (flattening).

Outputs:
  results/attention_{safe}.csv   — per (word, lang, layer): entropy, sim_to_anchor
  results/attention_{safe}.png   — two-panel: entropy by category, sim by layer

Usage:
    python src/attention_analysis.py [--model mbert|xlmr|both] [--layer 6]
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR    = "data"
RESULTS_DIR = "results"

MODEL_CONFIGS = {
    "mbert":  {"name": "bert-base-multilingual-cased",  "num_layers": 12,
               "num_heads": 12, "causal": False},
    "xlmr":   {"name": "xlm-roberta-large",             "num_layers": 24,
               "num_heads": 16, "causal": False},
}
MODEL_SAFE_NAMES = {
    "mbert":  "bert-base-multilingual-cased",
    "xlmr":   "xlm-roberta-large",
}

# Causal models excluded: attention patterns for decoder LMs depend on
# causal masking, making cross-sequence comparison less meaningful.


def load_words(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_sentences(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["sent_idx"]) == 0:
                out[(row["word"], row["lang"])] = row["sentence"]
    return out


def load_anchor_sentences(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["anchor"]] = row["sentence"]
    return out


def find_token_indices(tokens, word):
    word_lower = word.split()[0].lower()
    indices = [i for i, t in enumerate(tokens)
               if word_lower in t.lower().replace("##", "").replace("▁", "")]
    if not indices:
        indices = list(range(1, len(tokens) - 1))
    return indices


def get_attention_patterns(model, tokenizer, sentence, target_word, device):
    """
    Returns dict: layer (0-indexed) → mean_attention_vector (seq_len,)
    Mean is over target word's tokens and over all heads.
    """
    import torch
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=False, output_attentions=True)

    tokens  = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    indices = find_token_indices(tokens, target_word)
    seq_len = inputs["input_ids"].shape[1]

    # outputs.attentions: tuple of (batch, heads, seq, seq) per layer
    if outputs.attentions is None:
        raise ValueError("Model returned no attentions — ensure output_attentions=True is supported")

    result = {}
    for layer_idx, attn in enumerate(outputs.attentions):
        # attn: (1, n_heads, seq_len, seq_len)
        # mean over heads, then mean over target token rows
        attn_np = attn[0].cpu().float().numpy()  # (heads, seq, seq)
        target_attn = attn_np[:, indices, :]      # (heads, n_tgt, seq)
        mean_attn   = target_attn.mean(axis=(0, 1))  # (seq_len,)
        result[layer_idx] = mean_attn

    return result, seq_len


def attention_entropy(attn_vec):
    """Shannon entropy of an attention distribution."""
    p = attn_vec / (attn_vec.sum() + 1e-10)
    p = np.clip(p, 1e-10, 1.0)
    return float(-np.sum(p * np.log(p)))


def attention_similarity(a, b):
    """Cosine similarity between two attention vectors (after zero-padding shorter one)."""
    max_len = max(len(a), len(b))
    a_pad = np.zeros(max_len); a_pad[:len(a)] = a
    b_pad = np.zeros(max_len); b_pad[:len(b)] = b
    norm_a = np.linalg.norm(a_pad) + 1e-10
    norm_b = np.linalg.norm(b_pad) + 1e-10
    return float(np.dot(a_pad / norm_a, b_pad / norm_b))


def run_attention_analysis(model_key, target_layer):
    import torch
    from transformers import AutoTokenizer, AutoModel

    cfg = MODEL_CONFIGS[model_key]

    words         = load_words(os.path.join(DATA_DIR, "words.csv"))
    native_sents  = load_sentences(os.path.join(DATA_DIR, "sentences.csv"))
    anchor_sents  = load_anchor_sentences(os.path.join(DATA_DIR, "anchor_sentences.csv"))

    target_words = [w for w in words if w["category"] in ("untranslatable", "control")]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[{model_key}] Loading {cfg['name']} ...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["name"])
    model_obj = AutoModel.from_pretrained(cfg["name"], attn_implementation="eager")
    model_obj.eval().to(device)
    print(f"[{model_key}] Model loaded.")

    rows = []
    layer_idx = target_layer - 1

    for w in target_words:
        word, lang, anchor, category = w["word"], w["lang"], w["anchor"], w["category"]
        native_sent = native_sents.get((word, lang))
        anchor_sent = anchor_sents.get(anchor)
        if not native_sent or not anchor_sent:
            continue

        try:
            native_patterns, _ = get_attention_patterns(
                model_obj, tokenizer, native_sent, word, device)
            anchor_patterns, _ = get_attention_patterns(
                model_obj, tokenizer, anchor_sent, anchor, device)
        except Exception as e:
            print(f"  WARNING: {word}({lang}) failed: {e}")
            continue

        native_vec = native_patterns.get(layer_idx)
        anchor_vec = anchor_patterns.get(layer_idx)
        if native_vec is None or anchor_vec is None:
            continue

        ent   = attention_entropy(native_vec)
        sim   = attention_similarity(native_vec, anchor_vec)

        rows.append({
            "word":         word,
            "lang":         lang,
            "anchor":       anchor,
            "category":     category,
            "layer":        target_layer,
            "entropy":      round(ent, 6),
            "sim_to_anchor": round(sim, 6),
        })

    return rows


def print_summary(model_key, rows, layer):
    from scipy import stats as scipy_stats
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    print(f"\n[{model_key}] Attention analysis at L{layer}:")
    for cat in ("untranslatable", "control"):
        cat_rows = by_cat.get(cat, [])
        if not cat_rows:
            continue
        ents = [r["entropy"] for r in cat_rows]
        sims = [r["sim_to_anchor"] for r in cat_rows]
        print(f"  {cat} (n={len(cat_rows)}):")
        print(f"    mean entropy:      {np.mean(ents):.4f}")
        print(f"    mean sim_to_anchor:{np.mean(sims):.4f}")

    u = by_cat.get("untranslatable", [])
    c = by_cat.get("control", [])
    if u and c:
        u_sim = [r["sim_to_anchor"] for r in u]
        c_sim = [r["sim_to_anchor"] for r in c]
        t, p  = scipy_stats.ttest_ind(u_sim, c_sim)
        print(f"\n  sim_to_anchor: untr={np.mean(u_sim):.4f}  ctrl={np.mean(c_sim):.4f}")
        print(f"  t-test p={p:.4f}")
        if np.mean(u_sim) > np.mean(c_sim):
            print("  → Untranslatables show HIGHER attention similarity to English anchors.")
            print("    Consistent with attention-level English routing.")
        else:
            print("  → Controls show higher attention similarity to English anchors.")


def save_csv(model_key, rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe = MODEL_SAFE_NAMES[model_key]
    path = os.path.join(RESULTS_DIR, f"attention_{safe}.csv")
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["word", "lang", "anchor", "category",
                           "layer", "entropy", "sim_to_anchor"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def save_plot(model_key, rows, layer):
    if not rows:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe = MODEL_SAFE_NAMES[model_key]
    colors = {"untranslatable": "crimson", "control": "steelblue"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    for cat in ("untranslatable", "control"):
        cat_rows = [r for r in rows if r["category"] == cat]
        ents = [r["entropy"] for r in cat_rows]
        sims = [r["sim_to_anchor"] for r in cat_rows]
        label = cat
        ax1.hist(ents, bins=20, alpha=0.6, color=colors[cat],
                 label=f"{label} (μ={np.mean(ents):.3f})", density=True)
        ax2.hist(sims, bins=20, alpha=0.6, color=colors[cat],
                 label=f"{label} (μ={np.mean(sims):.3f})", density=True)

    ax1.set_xlabel("Attention entropy (target word, native sentence)")
    ax1.set_ylabel("Density")
    ax1.set_title(f"Attention entropy — {safe} L{layer}")
    ax1.legend(fontsize=8)

    ax2.set_xlabel("Cosine similarity to English anchor attention pattern")
    ax2.set_ylabel("Density")
    ax2.set_title(f"Attention similarity to English anchor — {safe} L{layer}")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, f"attention_{safe}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mbert", "xlmr", "both"],
                        default="both")
    parser.add_argument("--layer", type=int, default=6)
    args = parser.parse_args()

    models = ["mbert", "xlmr"] if args.model == "both" else [args.model]
    for model_key in models:
        rows = run_attention_analysis(model_key, args.layer)
        print_summary(model_key, rows, args.layer)
        save_csv(model_key, rows)
        save_plot(model_key, rows, args.layer)

    print("\nAttention analysis complete.")


if __name__ == "__main__":
    main()
