"""
Decoder anchor rank test: behavioral consequence for Llama-3.1-8B.

For encoder models (mBERT, XLM-R), the MLM anchor intrusion test checks
whether the English anchor token appears in the top-k predictions when the
target word is masked. For a causal decoder, the equivalent test is:

At the token position of the native target word W in sentence S, what
probability does Llama-3.1 assign to the English anchor token A?

High P(A | context_before_W) means: the model "wants" to output the English
anchor at the position where the native word appears. This is a direct
behavioral signature of the English-anchor routing hypothesis for decoders.

Prediction: untranslatables should have HIGHER P(anchor | context) than
controls, because the model is more likely to route to the English anchor
approximation at positions where culturally specific words appear.

Method:
  For each (word, lang) in our dataset, for each of the 3 native sentences:
    1. Tokenize the sentence
    2. Find the first token position of the target word
    3. Run a causal LM forward pass on tokens[0:pos]
    4. Read log P(anchor_token | tokens[0:pos]) from the output logits
    5. Also record rank of anchor token in the sorted vocabulary
  Average across 3 sentences.

Outputs:
  results/decoder_anchor_rank.csv  — per word: log_p_anchor, rank_anchor, category
  results/decoder_anchor_rank.png  — distributions + t-test comparison

Usage:
    python src/decoder_anchor_rank.py [--model llama31]
"""

import argparse
import csv
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR    = "data"
RESULTS_DIR = "results"

MODEL_CONFIGS = {
    "llama31": {
        "name": "meta-llama/Llama-3.1-8B",
        "safe": "meta-llama_Llama-3.1-8B",
    },
}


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


def load_anchor_sentences():
    with open(os.path.join(DATA_DIR, "anchor_sentences.csv"), encoding="utf-8") as f:
        return {r["anchor"]: r["sentence"] for r in csv.DictReader(f)}


def find_word_token_pos(tokenizer, sentence, word):
    """
    Find the first token index corresponding to the target word.
    Returns the 0-indexed position in the token sequence (after BOS if present).
    """
    word_lower = word.split()[0].lower()
    tokens = tokenizer.tokenize(sentence)
    for i, t in enumerate(tokens):
        clean = t.replace("▁", "").replace("Ġ", "").lower()
        if word_lower in clean or clean in word_lower:
            return i + 1  # +1 for BOS token
    # Fallback: middle of sequence
    return max(1, len(tokens) // 2)


def get_anchor_log_prob_and_rank(model, tokenizer, sentence, target_word,
                                  anchor, device):
    """
    Compute log P(anchor_token | prefix_before_target_word) and
    rank of anchor token in vocabulary.

    Returns (log_prob, rank) or (None, None) on failure.
    """
    import torch

    # Tokenize full sentence
    enc = tokenizer(sentence, return_tensors="pt",
                    truncation=True, max_length=128).to(device)
    input_ids = enc["input_ids"][0]
    seq_len   = len(input_ids)

    # Find target word position
    target_pos = find_word_token_pos(tokenizer, sentence, target_word)
    target_pos = min(target_pos, seq_len - 1)

    # Get anchor token IDs
    anchor_tokens = tokenizer.tokenize(" " + anchor)  # space prefix for subword
    anchor_ids    = tokenizer.convert_tokens_to_ids(anchor_tokens)
    anchor_ids    = [aid for aid in anchor_ids if aid != tokenizer.unk_token_id]
    if not anchor_ids:
        return None, None

    # Run model on prefix [0:target_pos] to get logits at target_pos
    prefix = input_ids[:target_pos].unsqueeze(0)
    with torch.no_grad():
        out = model(prefix)
    logits = out.logits[0, -1, :]  # (vocab_size,) — logits for next token

    log_probs = torch.log_softmax(logits, dim=-1).cpu().float().numpy()

    # Best anchor log prob (max over anchor tokens)
    best_log_p = float(np.max([log_probs[aid] for aid in anchor_ids
                                if aid < len(log_probs)]))

    # Rank of best anchor token
    sorted_ids = np.argsort(-log_probs)
    best_aid   = anchor_ids[np.argmax([log_probs[aid] for aid in anchor_ids
                                       if aid < len(log_probs)])]
    rank = int(np.where(sorted_ids == best_aid)[0][0]) + 1  # 1-indexed

    return best_log_p, rank


def run(model_key):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    cfg  = MODEL_CONFIGS[model_key]
    name = cfg["name"]
    safe = cfg["safe"]

    words     = load_words()
    sents     = load_sentences()
    anc_sents = load_anchor_sentences()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {name} ...")
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, local_files_only=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.eval().to(device)
    print(f"Loaded. device={device}")

    rows = []
    for i, w in enumerate(words):
        word, lang, anchor, category = w["word"], w["lang"], w["anchor"], w["category"]
        word_sents = sents.get((word, lang), [])
        if not word_sents:
            continue

        log_ps, ranks = [], []
        for sentence in word_sents:
            lp, rank = get_anchor_log_prob_and_rank(
                model, tokenizer, sentence, word, anchor, device)
            if lp is not None:
                log_ps.append(lp)
                ranks.append(rank)

        if not log_ps:
            continue

        rows.append({
            "word":         word,
            "lang":         lang,
            "anchor":       anchor,
            "category":     category,
            "log_p_anchor": round(float(np.mean(log_ps)), 6),
            "rank_anchor":  int(np.median(ranks)),
        })

        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(words)} done")

    del model
    import gc; gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return rows, safe


def summarize(rows, safe):
    from scipy import stats as sc

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    print(f"\n{'='*60}")
    print(f"Decoder anchor rank test — {safe}:")
    for cat in ("untranslatable", "control"):
        cat_rows = by_cat.get(cat, [])
        if not cat_rows:
            continue
        lps   = [r["log_p_anchor"] for r in cat_rows]
        ranks = [r["rank_anchor"]  for r in cat_rows]
        print(f"  {cat} (n={len(cat_rows)}):")
        print(f"    mean log P(anchor): {np.mean(lps):.4f}")
        print(f"    median rank:        {np.median(ranks):.0f}")

    u = by_cat.get("untranslatable", [])
    c = by_cat.get("control", [])
    if u and c:
        u_lp = [r["log_p_anchor"] for r in u]
        c_lp = [r["log_p_anchor"] for r in c]
        t, p = sc.ttest_ind(u_lp, c_lp)
        d = (np.mean(u_lp) - np.mean(c_lp)) / (
            np.std(u_lp + c_lp, ddof=1) + 1e-10)
        print(f"\n  log P(anchor): untr={np.mean(u_lp):.4f}  "
              f"ctrl={np.mean(c_lp):.4f}  t={t:.3f}  p={p:.4f}  Cohen's d={d:.3f}")
        if np.mean(u_lp) > np.mean(c_lp) and p < 0.10:
            print("  → Untranslatables have HIGHER P(English anchor) at target position.")
            print("    Decoder routes more readily to English anchor for untranslatables.")
            print("    Behavioral consequence confirmed for decoder model.")
        elif np.mean(u_lp) < np.mean(c_lp) and p < 0.10:
            print("  → Controls have higher P(English anchor) — they ARE the translation.")
        else:
            print("  → No significant difference (p≥0.10).")

        # Rank comparison
        u_rank = [r["rank_anchor"] for r in u]
        c_rank = [r["rank_anchor"] for r in c]
        t2, p2 = sc.ttest_ind(u_rank, c_rank)
        print(f"\n  rank: untr={np.mean(u_rank):.0f}  "
              f"ctrl={np.mean(c_rank):.0f}  p={p2:.4f}")


def save_csv(rows, safe):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "decoder_anchor_rank.csv")
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["word","lang","anchor","category",
                           "log_p_anchor","rank_anchor"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def save_plot(rows, safe):
    if not rows:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    colors = {"untranslatable": "crimson", "control": "steelblue"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    for cat in ("untranslatable", "control"):
        cat_rows = [r for r in rows if r["category"] == cat]
        lps   = [r["log_p_anchor"] for r in cat_rows]
        ranks = [np.log10(r["rank_anchor"] + 1) for r in cat_rows]
        ax1.hist(lps, bins=20, alpha=0.65, color=colors[cat],
                 label=f"{cat} (μ={np.mean(lps):.3f})", density=True)
        ax2.hist(ranks, bins=20, alpha=0.65, color=colors[cat],
                 label=f"{cat} (μ log-rank={np.mean(ranks):.2f})", density=True)

    ax1.set_xlabel("log P(English anchor | prefix context)")
    ax1.set_ylabel("Density")
    ax1.set_title(f"Decoder anchor probability — {safe.split('_')[-1]}\n"
                  f"(higher = model more likely to output English anchor)")
    ax1.legend(fontsize=8)
    ax2.set_xlabel("log₁₀(anchor rank + 1)")
    ax2.set_ylabel("Density")
    ax2.set_title("English anchor rank in decoder predictions")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "decoder_anchor_rank.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_CONFIGS.keys()),
                        default="llama31")
    args = parser.parse_args()
    rows, safe = run(args.model)
    summarize(rows, safe)
    save_csv(rows, safe)
    save_plot(rows, safe)
    print("\nDecoder anchor rank test complete.")


if __name__ == "__main__":
    main()
