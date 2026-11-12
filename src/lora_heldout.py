"""
Held-out LoRA test (reviewer #6 circularity): the native LoRA in the paper is
trained on the same per-word sentences used to measure Delta_L, so "fine-tuning
reduces flattening" could be near-tautological. Here we break that overlap:
split the untranslatable+control words into a TRAIN and a disjoint HELD-OUT set,
train the native LoRA only on TRAIN-word sentences, and measure the Delta_L
change on the HELD-OUT words (never seen in fine-tuning). If output-preparation
flattening still drops on held-out words, the trainable-locus claim is not an
artifact of training on the measurement data.

Model: meta-llama/Llama-3.1-8B (cached; same model as the steering analysis).
LoRA recipe matches src/lora_intervention.py (r=8, q/v, 3 epochs, lr 2e-4).

Usage:
    python src/lora_heldout.py [--epochs 3] [--rank 8] [--holdout-frac 0.4] [--seed 0]
Outputs:
    results/lora_heldout_summary.json
"""

import argparse
import json
import os

import numpy as np

from lora_intervention import (
    DATA_DIR, RESULTS_DIR, load_words, load_sentences, load_anchor_sentences,
    build_training_texts, train_lora, extract_d_en_lora, compute_delta,
)

MODEL = "meta-llama/Llama-3.1-8B"
OUTPUT_LAYERS = list(range(21, 32))   # L21-31, output preparation (1-indexed)
INPUT_LAYERS = [1, 2, 3]              # input routing (control)


def mean_delta(rows, layers):
    vals = [compute_delta(rows, l) for l in layers]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--holdout-frac", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    words = load_words(os.path.join(DATA_DIR, "words.csv"))
    sentences = load_sentences(os.path.join(DATA_DIR, "sentences.csv"))
    anchor_sents = load_anchor_sentences(os.path.join(DATA_DIR, "anchor_sentences.csv"))

    core = [w for w in words if w["category"] in ("untranslatable", "control")]
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(core))
    n_test = max(2, int(round(args.holdout_frac * len(core))))
    test_idx = set(perm[:n_test].tolist())
    test_words = [core[i] for i in range(len(core)) if i in test_idx]
    train_words = [core[i] for i in range(len(core)) if i not in test_idx]

    def n_cat(ws, c):
        return sum(1 for w in ws if w["category"] == c)
    print(f"train {len(train_words)} (untr {n_cat(train_words,'untranslatable')}/"
          f"ctrl {n_cat(train_words,'control')}); "
          f"held-out {len(test_words)} (untr {n_cat(test_words,'untranslatable')}/"
          f"ctrl {n_cat(test_words,'control')})")

    train_texts = build_training_texts(train_words, sentences)
    print(f"training texts: {len(train_texts)} sentences (TRAIN words only)")

    print(f"\nLoading {MODEL} ...")
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, torch_dtype=torch.float16).eval().to(device)

    print("\nBase Delta_L on held-out words ...")
    base_rows = extract_d_en_lora(model, tok, test_words, sentences, anchor_sents, device)
    base_out = mean_delta(base_rows, OUTPUT_LAYERS)
    base_in = mean_delta(base_rows, INPUT_LAYERS)

    print(f"\nTraining native LoRA on {len(train_texts)} TRAIN sentences ...")
    model = train_lora(model, tok, train_texts, args.epochs, args.rank, device)

    print("\nLoRA Delta_L on held-out words ...")
    lora_rows = extract_d_en_lora(model, tok, test_words, sentences, anchor_sents, device)
    lora_out = mean_delta(lora_rows, OUTPUT_LAYERS)
    lora_in = mean_delta(lora_rows, INPUT_LAYERS)

    res = {
        "model": MODEL, "epochs": args.epochs, "rank": args.rank,
        "holdout_frac": args.holdout_frac, "seed": args.seed,
        "n_train_words": len(train_words), "n_heldout_words": len(test_words),
        "heldout_base_dL_out": base_out, "heldout_lora_dL_out": lora_out,
        "heldout_out_change": (lora_out - base_out) if (base_out is not None and lora_out is not None) else None,
        "heldout_base_dL_in": base_in, "heldout_lora_dL_in": lora_in,
        "heldout_in_change": (lora_in - base_in) if (base_in is not None and lora_in is not None) else None,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "lora_heldout_summary.json")
    json.dump(res, open(path, "w"), indent=2)
    print(f"\nSaved {path}")
    print(f"  HELD-OUT output-prep Delta_L: {base_out:+.4f} -> {lora_out:+.4f} "
          f"(change {res['heldout_out_change']:+.4f})")
    print(f"  HELD-OUT input-routing Delta_L: {base_in:+.4f} -> {lora_in:+.4f} "
          f"(change {res['heldout_in_change']:+.4f})")


if __name__ == "__main__":
    main()
