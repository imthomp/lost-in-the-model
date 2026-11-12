"""
MLM anchor intrusion test: behavioral consequence of semantic flattening.

If untranslatable words are geometrically "flattened" toward their English
anchors, this should have a measurable behavioral consequence at the prediction
level: when the model is asked to fill in a masked untranslatable word, it
should assign disproportionately HIGH probability to the English anchor (or
to English-anchor-adjacent words) compared to control words.

Method (mBERT / XLM-R — masked LM):
  For each (word, lang) pair:
    1. Find the word tokens in the native sentence.
    2. Replace those tokens with [MASK].
    3. Run the masked LM head; collect log P over the full vocabulary.
    4. Record:
         P_native  = sum of log P over the original native word tokens
         P_anchor  = sum of log P over the English anchor word tokens
         rank_anchor = vocabulary rank of the first anchor token
         confusion_ratio = exp(P_anchor) / (exp(P_native) + exp(P_anchor))
  5. Compare untranslatable vs. control on confusion_ratio and rank_anchor.

Prediction: untranslatables show higher confusion_ratio (model confuses them
with their English anchor more than controls are confused with their English
translations).  This is a direct behavioral signature of flattening.

Note on controls: control words ARE the best translation of their anchor,
so some confusion ratio is expected. The comparison is about the RELATIVE
confusion: untranslatables should show MORE confusion than controls despite
having no exact English equivalent.

Outputs:
  results/mlm_anchor_test_{safe}.csv   — per (word, lang): P_native, P_anchor,
                                          confusion_ratio, rank_anchor, category
  results/mlm_anchor_test_{safe}.png   — distribution of confusion_ratio by category

Usage:
    python src/mlm_anchor_test.py [--model mbert|xlmr|both] [--layer 6]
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
    "mbert": {"name": "bert-base-multilingual-cased",  "mask_token": "[MASK]"},
    "xlmr":  {"name": "xlm-roberta-large",             "mask_token": "<mask>"},
}
MODEL_SAFE_NAMES = {
    "mbert": "bert-base-multilingual-cased",
    "xlmr":  "xlm-roberta-large",
}


def load_words():
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        return [r for r in csv.DictReader(f)
                if r["category"] in ("untranslatable", "control")]


def load_sentences():
    out = {}
    with open(os.path.join(DATA_DIR, "sentences.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["sent_idx"]) == 0:
                out[(row["word"], row["lang"])] = row["sentence"]
    return out


def load_anchor_sentences():
    with open(os.path.join(DATA_DIR, "anchor_sentences.csv"), encoding="utf-8") as f:
        return {row["anchor"]: row["sentence"] for row in csv.DictReader(f)}


def find_word_token_ids(tokenizer, sentence, word):
    """
    Return a list of token-position indices corresponding to the target word
    within the full tokenized sentence (including special tokens).
    Falls back to all non-special positions if word not found.
    """
    tokens = tokenizer.tokenize(sentence)
    word_lower = word.split()[0].lower()
    indices = [i for i, t in enumerate(tokens)
               if word_lower in t.lower().replace("▁", "").replace("##", "").replace("Ġ", "")]
    if not indices:
        indices = list(range(len(tokens)))
    # Offset by 1 for the leading [CLS] / <s>
    return [i + 1 for i in indices]


def token_log_prob(logits, token_ids):
    """
    Given logits at a single masked position (vocab_size,) and a list of
    token IDs, return the max log-softmax probability over those IDs.
    We use max (not sum) because for multi-token words we're asking whether
    ANY of the anchor tokens appears in the top predictions.
    """
    import torch
    lp = torch.log_softmax(logits, dim=-1)
    return float(lp[token_ids].max().item())


def run_model(model_key):
    import torch
    from transformers import AutoTokenizer, AutoModelForMaskedLM

    cfg  = MODEL_CONFIGS[model_key]
    safe = MODEL_SAFE_NAMES[model_key]

    words    = load_words()
    sents    = load_sentences()
    anc_sents = load_anchor_sentences()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[{model_key}] Loading {cfg['name']} ...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["name"])
    model     = AutoModelForMaskedLM.from_pretrained(cfg["name"])
    model.eval().to(device)
    mask_id = tokenizer.convert_tokens_to_ids(cfg["mask_token"])
    print(f"[{model_key}] Model loaded. mask_id={mask_id}")

    rows = []
    for w in words:
        word, lang, anchor, category = w["word"], w["lang"], w["anchor"], w["category"]
        sentence = sents.get((word, lang))
        if not sentence:
            continue

        # Tokenize full sentence
        enc = tokenizer(sentence, return_tensors="pt",
                        truncation=True, max_length=128)
        input_ids = enc["input_ids"][0].clone()
        seq_len   = input_ids.shape[0]

        # Find word token positions
        word_positions = find_word_token_ids(tokenizer, sentence, word)
        word_positions = [p for p in word_positions if p < seq_len]
        if not word_positions:
            continue

        # Get token IDs for the original word
        native_tok_ids = [input_ids[p].item() for p in word_positions]

        # Get token IDs for English anchor (single word, first token)
        anchor_tokens  = tokenizer.tokenize(anchor)
        anchor_tok_ids = tokenizer.convert_tokens_to_ids(anchor_tokens)
        anchor_tok_ids = [tid for tid in anchor_tok_ids if tid != tokenizer.unk_token_id]
        if not anchor_tok_ids:
            continue

        # Mask the first word position and predict
        masked_ids = input_ids.clone()
        masked_ids[word_positions[0]] = mask_id

        import torch as _torch
        with _torch.no_grad():
            logits = model(
                input_ids=masked_ids.unsqueeze(0).to(device),
                attention_mask=enc["attention_mask"].to(device)
            ).logits[0, word_positions[0]]  # (vocab_size,)

        lp_native = token_log_prob(logits, native_tok_ids)
        lp_anchor = token_log_prob(logits, anchor_tok_ids)

        # confusion_ratio: proportion of probability mass on anchor vs. native
        p_native  = np.exp(lp_native)
        p_anchor  = np.exp(lp_anchor)
        confusion  = p_anchor / (p_native + p_anchor + 1e-12)

        # rank of best anchor token in sorted predictions
        import torch as _torch2
        lp_all = _torch2.log_softmax(logits, dim=-1).cpu().numpy()
        sorted_ids = np.argsort(-lp_all)
        best_anchor_tid = anchor_tok_ids[np.argmax([lp_all[tid] for tid in anchor_tok_ids])]
        rank_anchor = int(np.where(sorted_ids == best_anchor_tid)[0][0]) + 1  # 1-indexed

        rows.append({
            "word":           word,
            "lang":           lang,
            "anchor":         anchor,
            "category":       category,
            "lp_native":      round(lp_native, 6),
            "lp_anchor":      round(lp_anchor, 6),
            "confusion_ratio":round(confusion, 6),
            "rank_anchor":    rank_anchor,
        })

    # Cleanup
    del model
    import gc
    gc.collect()
    if device.type == "cuda":
        import torch
        torch.cuda.empty_cache()

    return rows


def print_summary(model_key, rows):
    from scipy import stats as scipy_stats
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    safe = MODEL_SAFE_NAMES[model_key]
    print(f"\n[{model_key}] MLM anchor intrusion test ({safe}):")
    for cat in ("untranslatable", "control"):
        cat_rows = by_cat.get(cat, [])
        if not cat_rows:
            continue
        conf = [r["confusion_ratio"] for r in cat_rows]
        ranks = [r["rank_anchor"] for r in cat_rows]
        print(f"  {cat} (n={len(cat_rows)}):")
        print(f"    mean confusion_ratio: {np.mean(conf):.4f}  "
              f"median: {np.median(conf):.4f}")
        print(f"    mean rank_anchor:     {np.mean(ranks):.1f}  "
              f"median: {np.median(ranks):.1f}")

    u = by_cat.get("untranslatable", [])
    c = by_cat.get("control", [])
    if u and c:
        u_conf = [r["confusion_ratio"] for r in u]
        c_conf = [r["confusion_ratio"] for r in c]
        t, p   = scipy_stats.ttest_ind(u_conf, c_conf)
        d      = (np.mean(u_conf) - np.mean(c_conf)) / (
            np.std(u_conf + c_conf, ddof=1) + 1e-10)
        print(f"\n  confusion_ratio: untr={np.mean(u_conf):.4f}  "
              f"ctrl={np.mean(c_conf):.4f}  t={t:.3f}  p={p:.4f}  Cohen's d={d:.3f}")
        if np.mean(u_conf) > np.mean(c_conf) and p < 0.10:
            print("  → Untranslatables are more confused with their English anchor.")
            print("    Geometric flattening propagates to prediction-level English routing.")
        elif np.mean(u_conf) < np.mean(c_conf):
            print("  → Controls show higher confusion (they ARE the translation — expected).")
            print("    Untranslatable anchor intrusion is LOWER, against the hypothesis.")
        else:
            print("  → No significant difference (p≥0.10).")

        # rank comparison
        u_rank = [r["rank_anchor"] for r in u]
        c_rank = [r["rank_anchor"] for r in c]
        t2, p2 = scipy_stats.ttest_ind(u_rank, c_rank)
        print(f"\n  rank_anchor:    untr={np.mean(u_rank):.1f}  "
              f"ctrl={np.mean(c_rank):.1f}  p={p2:.4f}")


def save_csv(model_key, rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe = MODEL_SAFE_NAMES[model_key]
    path = os.path.join(RESULTS_DIR, f"mlm_anchor_test_{safe}.csv")
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["word", "lang", "anchor", "category",
                           "lp_native", "lp_anchor", "confusion_ratio", "rank_anchor"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def save_plot(model_key, rows):
    if not rows:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe   = MODEL_SAFE_NAMES[model_key]
    colors = {"untranslatable": "crimson", "control": "steelblue"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    for cat in ("untranslatable", "control"):
        cat_rows = [r for r in rows if r["category"] == cat]
        conf  = [r["confusion_ratio"] for r in cat_rows]
        ranks = [np.log10(r["rank_anchor"] + 1) for r in cat_rows]  # log-rank
        mu_c  = np.mean(conf)
        mu_r  = np.mean(ranks)
        ax1.hist(conf,  bins=25, alpha=0.6, color=colors[cat],
                 label=f"{cat} (μ={mu_c:.3f})", density=True)
        ax2.hist(ranks, bins=25, alpha=0.6, color=colors[cat],
                 label=f"{cat} (μ log rank={mu_r:.2f})", density=True)

    ax1.set_xlabel("Confusion ratio P(anchor) / (P(anchor) + P(native))")
    ax1.set_ylabel("Density")
    ax1.set_title(f"Anchor confusion ratio — {model_key}")
    ax1.legend(fontsize=8)

    ax2.set_xlabel("log₁₀(rank of English anchor token + 1)")
    ax2.set_ylabel("Density")
    ax2.set_title(f"English anchor token rank — {model_key}")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, f"mlm_anchor_test_{safe}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mbert", "xlmr", "both"], default="both")
    args = parser.parse_args()

    models = ["mbert", "xlmr"] if args.model == "both" else [args.model]
    for model_key in models:
        rows = run_model(model_key)
        print_summary(model_key, rows)
        save_csv(model_key, rows)
        save_plot(model_key, rows)

    print("\nMLM anchor intrusion test complete.")


if __name__ == "__main__":
    main()
