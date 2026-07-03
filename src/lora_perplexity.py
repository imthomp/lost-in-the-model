"""
LoRA language-modeling sanity check (reviewer #6): does the native-text LoRA that
reduces geometric flattening degrade language modeling? A LoRA that lowers
flattening while inflating perplexity would be a pyrrhic remedy.

We measure corpus perplexity for the base model vs the native-text LoRA on two
held-out eval sets:
  (1) held-out native sentences (20% split never seen in training) -- in-domain
      generalization;
  (2) the English anchor sentences -- a general-English probe for catastrophic
      forgetting.

Model: meta-llama/Llama-3.1-8B (cached; same family as the steering analysis).
LoRA recipe matches src/lora_intervention.py (r=8, q/v, 3 epochs, lr 2e-4).

Usage:
    python src/lora_perplexity.py [--epochs 3] [--rank 8] [--seed 0]
Outputs:
    results/lora_perplexity.json
"""

import argparse
import json
import os

import numpy as np

from lora_intervention import (
    DATA_DIR, RESULTS_DIR, load_words, load_sentences,
    load_anchor_sentences, build_training_texts, train_lora,
)

MODEL = "meta-llama/Llama-3.1-8B"


def corpus_perplexity(model, tok, texts, device, max_length=128):
    """Token-weighted corpus perplexity = exp(sum NLL / sum tokens)."""
    import torch
    model.eval()
    total_nll, total_tok = 0.0, 0
    with torch.no_grad():
        for t in texts:
            enc = tok(t, return_tensors="pt", truncation=True,
                      max_length=max_length).to(device)
            ids = enc["input_ids"]
            if ids.shape[1] < 2:
                continue
            out = model(**enc, labels=ids)
            # out.loss is mean NLL over the (n-1) predicted tokens
            n_pred = ids.shape[1] - 1
            total_nll += float(out.loss) * n_pred
            total_tok += n_pred
    return float(np.exp(total_nll / max(total_tok, 1))), total_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    words = load_words(os.path.join(DATA_DIR, "words.csv"))
    sentences = load_sentences(os.path.join(DATA_DIR, "sentences.csv"))
    anchor_sents = load_anchor_sentences(os.path.join(DATA_DIR, "anchor_sentences.csv"))

    all_native = build_training_texts(words, sentences)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(all_native))
    n_eval = max(1, int(round(0.2 * len(all_native))))
    eval_idx = set(perm[:n_eval].tolist())
    eval_native = [all_native[i] for i in range(len(all_native)) if i in eval_idx]
    train_native = [all_native[i] for i in range(len(all_native)) if i not in eval_idx]
    eval_english = list(anchor_sents.values())
    print(f"native: {len(train_native)} train / {len(eval_native)} held-out eval; "
          f"english probe: {len(eval_english)} sentences")

    print(f"\nLoading {MODEL} ...")
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, torch_dtype=torch.float16).eval().to(device)

    print("\nBase perplexity ...")
    base_native, n1 = corpus_perplexity(model, tok, eval_native, device)
    base_english, n2 = corpus_perplexity(model, tok, eval_english, device)
    print(f"  base  held-out native ppl = {base_native:.3f} ({n1} tok)")
    print(f"  base  english-probe   ppl = {base_english:.3f} ({n2} tok)")

    print(f"\nTraining native LoRA (r={args.rank}, {args.epochs} ep) on {len(train_native)} sentences ...")
    model = train_lora(model, tok, train_native, args.epochs, args.rank, device)

    print("\nLoRA perplexity ...")
    lora_native, _ = corpus_perplexity(model, tok, eval_native, device)
    lora_english, _ = corpus_perplexity(model, tok, eval_english, device)
    print(f"  lora  held-out native ppl = {lora_native:.3f}")
    print(f"  lora  english-probe   ppl = {lora_english:.3f}")

    res = {
        "model": MODEL, "epochs": args.epochs, "rank": args.rank, "seed": args.seed,
        "n_train_native": len(train_native), "n_eval_native": len(eval_native),
        "n_eval_english": len(eval_english),
        "ppl_base_native": base_native, "ppl_lora_native": lora_native,
        "ppl_base_english": base_english, "ppl_lora_english": lora_english,
        "native_ppl_ratio": lora_native / base_native,
        "english_ppl_ratio": lora_english / base_english,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "lora_perplexity.json")
    json.dump(res, open(path, "w"), indent=2)
    print(f"\nSaved {path}")
    print(f"  native ppl {base_native:.2f} -> {lora_native:.2f} "
          f"({(res['native_ppl_ratio']-1)*100:+.1f}%)")
    print(f"  english ppl {base_english:.2f} -> {lora_english:.2f} "
          f"({(res['english_ppl_ratio']-1)*100:+.1f}%)")


if __name__ == "__main__":
    main()
