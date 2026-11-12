"""
Surprisal analysis: do models assign higher surprisal to untranslatable words
than to matched controls in the same sentence slot?

For encoder models (mBERT, XLM-R): pseudo-log-likelihood (PLL) scoring.
  For each token t_i in the target word:
    Mask t_i and compute log P(t_i | context\t_i) from the MLM head.
  PLL = sum of log P(t_i | context) over target word tokens.

For decoder model (Llama-3): standard causal LM log-probability.
  Sum log P(t_i | t_1..t_{i-1}) over target word tokens.

Surprisal = -PLL (higher = more surprising = less well-modeled).

Prediction: untranslatable words should have HIGHER surprisal than controls,
because they are under-represented in pre-training data and the model has
not learned strong native-language representations for them.

Outputs:
  results/surprisal_{safe}.csv   — per word: surprisal, n_tokens, category
  results/surprisal_{safe}.png   — violin plot surprisal by category

Usage:
    python src/surprisal.py [--model mbert|xlmr|llama3|both|all] [--dry-run]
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
    "mbert":  {"name": "bert-base-multilingual-cased",  "num_layers": 12, "causal": False},
    "xlmr":   {"name": "xlm-roberta-large",             "num_layers": 24, "causal": False},
    "llama3": {"name": "meta-llama/Meta-Llama-3-8B",    "num_layers": 32, "causal": True},
    "aya":    {"name": "CohereForAI/aya-expanse-8b",    "num_layers": 32, "causal": True},
}
MODEL_SAFE_NAMES = {
    "mbert":  "bert-base-multilingual-cased",
    "xlmr":   "xlm-roberta-large",
    "llama3": "meta-llama_Meta-Llama-3-8B",
    "aya":    "CohereForAI_aya-expanse-8b",
}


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


def find_target_indices(tokens, word):
    word_lower = word.split()[0].lower()
    indices = [i for i, t in enumerate(tokens)
               if word_lower in t.lower().replace("##", "").replace("▁", "")]
    return indices if indices else list(range(1, len(tokens) - 1))


# ── MLM pseudo-log-likelihood ─────────────────────────────────────────────────

def pll_score(model, tokenizer, sentence, target_word, device):
    """
    Pseudo-log-likelihood for target_word tokens in sentence.
    Returns (pll_sum, n_tokens).
    """
    import torch
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    tokens  = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    indices = find_target_indices(tokens, target_word)

    pll = 0.0
    mask_id = tokenizer.mask_token_id

    for idx in indices:
        masked = inputs["input_ids"].clone()
        masked[0, idx] = mask_id
        with torch.no_grad():
            logits = model(input_ids=masked,
                           attention_mask=inputs["attention_mask"]).logits
        log_probs = torch.log_softmax(logits[0, idx], dim=-1)
        true_tok  = inputs["input_ids"][0, idx].item()
        pll      += log_probs[true_tok].item()

    return pll, len(indices)


# ── Causal LM log-probability ─────────────────────────────────────────────────

def causal_lm_score(model, tokenizer, sentence, target_word, device):
    """
    Sum of causal log P(t_i | t_<i) over target_word tokens.
    Returns (log_prob_sum, n_tokens).
    """
    import torch
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    tokens  = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    indices = find_target_indices(tokens, target_word)

    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        # logits: (1, seq_len, vocab)
        logits  = outputs.logits

    log_probs = torch.log_softmax(logits[0], dim=-1)  # (seq_len, vocab)
    total = 0.0
    for idx in indices:
        if idx == 0:
            continue
        true_tok = inputs["input_ids"][0, idx].item()
        total   += log_probs[idx - 1, true_tok].item()  # predict token at idx from idx-1

    return total, len(indices)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_surprisal(model_key):
    import torch
    from transformers import AutoTokenizer, AutoModelForMaskedLM, AutoModelForCausalLM

    cfg      = MODEL_CONFIGS[model_key]
    is_causal = cfg["causal"]

    words     = load_words(os.path.join(DATA_DIR, "words.csv"))
    sentences = load_sentences(os.path.join(DATA_DIR, "sentences.csv"))
    target    = [w for w in words if w["category"] in ("untranslatable", "control")]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[{model_key}] Loading {cfg['name']} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if is_causal:
        model_obj = AutoModelForCausalLM.from_pretrained(
            cfg["name"],
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
    else:
        model_obj = AutoModelForMaskedLM.from_pretrained(cfg["name"])
    model_obj.eval().to(device)
    print(f"[{model_key}] Model loaded. Processing {len(target)} words ...")

    rows = []
    for i, w in enumerate(target):
        word, lang, category = w["word"], w["lang"], w["category"]
        sent = sentences.get((word, lang))
        if not sent:
            continue
        try:
            if is_causal:
                score, n_tok = causal_lm_score(model_obj, tokenizer, sent, word, device)
            else:
                score, n_tok = pll_score(model_obj, tokenizer, sent, word, device)
        except Exception as e:
            print(f"  WARNING: {word}({lang}) failed: {e}")
            continue

        surprisal = -score / max(n_tok, 1)  # per-token surprisal (nats)
        rows.append({
            "word":      word,
            "lang":      lang,
            "category":  category,
            "surprisal": round(surprisal, 6),
            "n_tokens":  n_tok,
            "score_type": "causal" if is_causal else "pll",
        })

        if (i + 1) % 20 == 0 or (i + 1) == len(target):
            print(f"  {i+1}/{len(target)}  last: {word}({lang}) surprisal={surprisal:.3f}")

    return rows


def print_summary(model_key, rows):
    from scipy import stats as scipy_stats
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["surprisal"])

    print(f"\n[{model_key}] Surprisal summary:")
    for cat in ("untranslatable", "control"):
        vals = by_cat.get(cat, [])
        if vals:
            print(f"  {cat} (n={len(vals)}): "
                  f"mean={np.mean(vals):.4f}  median={np.median(vals):.4f}  "
                  f"std={np.std(vals):.4f}")

    u = np.array(by_cat.get("untranslatable", []))
    c = np.array(by_cat.get("control", []))
    if len(u) and len(c):
        t, p = scipy_stats.ttest_ind(u, c)
        d    = (np.mean(u) - np.mean(c)) / np.sqrt((np.std(u)**2 + np.std(c)**2) / 2)
        print(f"  Δ surprisal (untr−ctrl): {np.mean(u)-np.mean(c):+.4f}")
        print(f"  t-test: t={t:.3f}  p={p:.4f}  Cohen's d={d:.3f}")
        if np.mean(u) > np.mean(c) and p < 0.05:
            print("  → Untranslatables have HIGHER surprisal. Under-modeling confirmed.")
        elif p >= 0.05:
            print("  → No significant surprisal difference.")
        else:
            print("  → Controls show higher surprisal (unexpected).")


def save_csv(model_key, rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe = MODEL_SAFE_NAMES[model_key]
    path = os.path.join(RESULTS_DIR, f"surprisal_{safe}.csv")
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["word", "lang", "category", "surprisal", "n_tokens", "score_type"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def save_plot(model_key, rows):
    if not rows:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe = MODEL_SAFE_NAMES[model_key]
    colors = {"untranslatable": "crimson", "control": "steelblue"}

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["surprisal"])

    cats = [c for c in ("untranslatable", "control") if c in by_cat]
    fig, ax = plt.subplots(figsize=(6, 4))
    parts = ax.violinplot([by_cat[c] for c in cats], positions=range(len(cats)),
                          showmedians=True)
    for pc, cat in zip(parts["bodies"], cats):
        pc.set_facecolor(colors[cat])
        pc.set_alpha(0.7)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats)
    ax.set_ylabel("Per-token surprisal (−log P, nats)")
    score_type = rows[0]["score_type"] if rows else ""
    ax.set_title(f"Surprisal ({score_type}) — {safe}")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, f"surprisal_{safe}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mbert", "xlmr", "llama3", "aya", "both", "all"],
                        default="both")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        words = load_words(os.path.join(DATA_DIR, "words.csv"))
        sents = load_sentences(os.path.join(DATA_DIR, "sentences.csv"))
        target = [w for w in words if w["category"] in ("untranslatable", "control")]
        print(f"--dry-run: {len(target)} words, {len(sents)} sentences loaded")
        return

    models = (["mbert", "xlmr"] if args.model == "both" else
              ["mbert", "xlmr", "llama3", "aya"] if args.model == "all" else
              [args.model])

    for model_key in models:
        rows = run_surprisal(model_key)
        print_summary(model_key, rows)
        save_csv(model_key, rows)
        save_plot(model_key, rows)

    print("\nSurprisal analysis complete.")


if __name__ == "__main__":
    main()
