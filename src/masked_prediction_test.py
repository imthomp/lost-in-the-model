"""
Native-language masked prediction test: behavioral consequence of flattening.

For each (word, lang) in our dataset:
  1. Mask the target word in each of its 3 native-language sentences
  2. Get top-50 MLM predictions from mBERT / XLM-R
  3. For each predicted token, compute its Zipf frequency in English
     (proxy for "how English-like is this prediction?")
  4. Report: mean English Zipf frequency of top-50 predictions
     ("English prediction score")

Prediction: if untranslatable words are more English-anchored, the model
should predict English-like words more often when masking untranslatable
words than when masking control words. Specifically:
  - Controls are exact translations: model predicts near-synonyms in the
    NATIVE language (high native frequency, low English frequency)
  - Untranslatables are approximate: model is "confused" and may predict
    words that are frequent in English (borrowed words, proper nouns,
    international vocabulary) more often

Also compute: rank of the English anchor word itself in the top-k
predictions (already done in mlm_anchor_test.py, this extends it with
the English prediction score metric).

This directly extends the MLM anchor intrusion result to measure the
DISTRIBUTIONAL SHIFT in predictions rather than just whether the anchor
appears.

Outputs:
  results/masked_pred_test_{safe}.csv  — per word: English pred score,
                                          anchor rank, category
  results/masked_pred_test_{safe}.png  — distributions + t-test

Usage:
    python src/masked_prediction_test.py [--model mbert|xlmr|both]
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
    "mbert": {"name": "bert-base-multilingual-cased",  "mask_token": "[MASK]"},
    "xlmr":  {"name": "xlm-roberta-large",             "mask_token": "<mask>"},
}
MODEL_SAFE = {
    "mbert": "bert-base-multilingual-cased",
    "xlmr":  "xlm-roberta-large",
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


def find_word_positions(tokenizer, sentence, word):
    """Find token positions of word in sentence. Returns list of 1-indexed positions."""
    tokens = tokenizer.tokenize(sentence)
    word_lower = word.split()[0].lower()
    indices = [i for i, t in enumerate(tokens)
               if word_lower in t.lower().replace("▁","").replace("##","").replace("Ġ","")]
    if not indices:
        indices = list(range(len(tokens)))
    return [i + 1 for i in indices]  # +1 for CLS token


def get_english_zipf(tokens_list):
    """
    Compute mean English Zipf frequency for a list of token strings.
    Higher = more common in English.
    """
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        return 0.0

    scores = []
    for t in tokens_list:
        # Clean token (remove wordpiece prefixes)
        clean = t.replace("▁","").replace("##","").replace("Ġ","").strip()
        if not clean or not clean.isalpha():
            scores.append(0.0)
            continue
        try:
            freq = zipf_frequency(clean, "en")
        except Exception:
            freq = 0.0
        scores.append(freq)
    return float(np.mean(scores)) if scores else 0.0


def run_model(model_key, top_k=50):
    import torch
    from transformers import AutoTokenizer, AutoModelForMaskedLM

    cfg  = MODEL_CONFIGS[model_key]
    safe = MODEL_SAFE[model_key]

    words     = load_words()
    sents     = load_sentences()
    anc_sents = load_anchor_sentences()

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[{model_key}] Loading {cfg['name']} ...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["name"], local_files_only=True)
    model     = AutoModelForMaskedLM.from_pretrained(cfg["name"], local_files_only=True)
    model.eval().to(device)
    mask_id   = tokenizer.convert_tokens_to_ids(cfg["mask_token"])
    print(f"  Loaded. device={device}")

    rows = []
    for w in words:
        word, lang, anchor, category = w["word"], w["lang"], w["anchor"], w["category"]
        word_sents = sents.get((word, lang), [])
        anc_sent   = anc_sents.get(anchor)
        if not word_sents:
            continue

        # Get anchor token ids (for rank computation)
        anchor_tokens = tokenizer.tokenize(anchor)
        anchor_ids    = set(tokenizer.convert_tokens_to_ids(anchor_tokens))
        anchor_ids.discard(tokenizer.unk_token_id)

        en_scores = []
        anchor_ranks = []

        for sentence in word_sents:
            enc = tokenizer(sentence, return_tensors="pt",
                            truncation=True, max_length=128)
            input_ids  = enc["input_ids"][0]
            seq_len    = input_ids.shape[0]

            positions = find_word_positions(tokenizer, sentence, word)
            positions = [p for p in positions if p < seq_len]
            if not positions:
                continue

            # Mask first word token position
            masked = input_ids.clone()
            masked[positions[0]] = mask_id

            with torch.no_grad():
                logits = model(
                    input_ids=masked.unsqueeze(0).to(device),
                    attention_mask=enc["attention_mask"].to(device)
                ).logits[0, positions[0]]  # (vocab_size,)

            # Top-k predictions
            topk_ids   = torch.topk(logits, top_k).indices.cpu().tolist()
            topk_tokens = tokenizer.convert_ids_to_tokens(topk_ids)

            # English prediction score
            en_score = get_english_zipf(topk_tokens)
            en_scores.append(en_score)

            # Rank of English anchor in sorted predictions
            if anchor_ids:
                sorted_ids = torch.argsort(logits, descending=True).cpu().tolist()
                best_rank  = min(
                    (sorted_ids.index(aid) + 1 for aid in anchor_ids
                     if aid in sorted_ids),
                    default=len(sorted_ids)
                )
                anchor_ranks.append(best_rank)

        if not en_scores:
            continue

        rows.append({
            "word":          word,
            "lang":          lang,
            "anchor":        anchor,
            "category":      category,
            "en_pred_score": round(float(np.mean(en_scores)), 6),
            "anchor_rank":   int(np.median(anchor_ranks)) if anchor_ranks else -1,
        })

    # Cleanup
    del model
    import gc; gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return rows


def summarize(model_key, rows):
    from scipy import stats as sc

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    safe = MODEL_SAFE[model_key]
    print(f"\n[{model_key}] Masked prediction test ({safe}):")

    for cat in ("untranslatable", "control"):
        cat_rows = by_cat.get(cat, [])
        if not cat_rows:
            continue
        scores = [r["en_pred_score"] for r in cat_rows]
        ranks  = [r["anchor_rank"]   for r in cat_rows if r["anchor_rank"] > 0]
        print(f"  {cat} (n={len(cat_rows)}):")
        print(f"    mean en_pred_score: {np.mean(scores):.4f}")
        print(f"    median anchor_rank: {np.median(ranks):.0f}")

    u = by_cat.get("untranslatable", [])
    c = by_cat.get("control", [])
    if u and c:
        u_scores = [r["en_pred_score"] for r in u]
        c_scores = [r["en_pred_score"] for r in c]
        t, p = sc.ttest_ind(u_scores, c_scores)
        d = (np.mean(u_scores) - np.mean(c_scores)) / (
            np.std(u_scores + c_scores, ddof=1) + 1e-10)
        print(f"\n  en_pred_score: untr={np.mean(u_scores):.4f}  "
              f"ctrl={np.mean(c_scores):.4f}  t={t:.3f}  p={p:.4f}  d={d:.3f}")
        if np.mean(u_scores) > np.mean(c_scores) and p < 0.10:
            print("  → Untranslatables predict MORE English-like completions.")
            print("    When the model fills in masked untranslatable words,")
            print("    it predicts English-vocabulary tokens more often than for controls.")
            print("    Consistent with: the model is English-anchored for untranslatables.")
        elif np.mean(u_scores) < np.mean(c_scores):
            print("  → Controls predict more English-like completions.")
        else:
            print("  → No significant difference (p≥0.10).")


def save_csv(model_key, rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe = MODEL_SAFE[model_key]
    path = os.path.join(RESULTS_DIR, f"masked_pred_test_{safe}.csv")
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["word","lang","anchor","category",
                           "en_pred_score","anchor_rank"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def save_plot(model_key, rows):
    if not rows:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe   = MODEL_SAFE[model_key]
    colors = {"untranslatable": "crimson", "control": "steelblue"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for cat in ("untranslatable", "control"):
        cat_rows = [r for r in rows if r["category"] == cat]
        scores = [r["en_pred_score"] for r in cat_rows]
        ax1.hist(scores, bins=20, alpha=0.65, color=colors[cat],
                 label=f"{cat} (μ={np.mean(scores):.3f})", density=True)
    ax1.set_xlabel("Mean English Zipf freq of top-50 MLM predictions")
    ax1.set_ylabel("Density")
    ax1.set_title(f"English prediction score — {model_key}\n"
                  f"(higher = model predicts more English-like completions)")
    ax1.legend(fontsize=8)

    for cat in ("untranslatable", "control"):
        cat_rows = [r for r in rows if r["category"] == cat
                    and r["anchor_rank"] > 0]
        ranks = [np.log10(r["anchor_rank"]+1) for r in cat_rows]
        mu = np.mean(ranks)
        ax2.hist(ranks, bins=20, alpha=0.65, color=colors[cat],
                 label=f"{cat} (μ log-rank={mu:.2f})", density=True)
    ax2.set_xlabel("log₁₀(anchor rank + 1)")
    ax2.set_ylabel("Density")
    ax2.set_title("English anchor rank in MLM predictions")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, f"masked_pred_test_{safe}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mbert","xlmr","both"], default="both")
    args = parser.parse_args()
    models = ["mbert","xlmr"] if args.model == "both" else [args.model]
    for mk in models:
        rows = run_model(mk)
        summarize(mk, rows)
        save_csv(mk, rows)
        save_plot(mk, rows)
    print("\nMasked prediction test complete.")


if __name__ == "__main__":
    main()
