"""
LoRA control experiment: English-text-trained LoRA as counterfactual.

The original lora_intervention.py fine-tunes Llama-3-8B on native-language
sentences and shows a ~50% reduction in Δ_L at L6. A reviewer will ask:
"Is this reduction language-specific, or just generic domain adaptation?"

This script trains an identical LoRA on the English ANCHOR sentences (from
anchor_sentences.csv) instead of native-language sentences. If the reduction
is specifically due to exposure to culturally-rich native-language text:
  → English LoRA should NOT reduce Δ_L (or should reduce it less)

If the reduction is just generic fine-tuning noise:
  → English LoRA should reduce Δ_L similarly to native LoRA

The three-way comparison (baseline / native LoRA / English LoRA) is the key
figure: a dissociation between them confirms the native LoRA result is
language-specific, not a generic fine-tuning artifact.

Outputs:
  results/lora_control_d_en.csv           — d_en under English-LoRA model
  results/lora_control_delta_comparison.csv — per-layer Δ_L: baseline / native / English
  results/lora_control.png                 — 3-way Δ_L plot

Usage:
    python src/lora_control.py [--dry-run] [--epochs 3] [--rank 8] [--layer 6]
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

LLAMA_MODEL = "meta-llama/Meta-Llama-3-8B"
LLAMA_SAFE  = "meta-llama_Meta-Llama-3-8B"
NUM_LAYERS  = 32


def cosine_distance(a, b):
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(1.0 - np.dot(a, b))


def load_words(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_sentences(path):
    sents = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sents[(row["word"], row["lang"])].append(row["sentence"])
    return dict(sents)


def load_anchor_sentences(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["anchor"]] = row["sentence"]
    return out


def build_english_training_texts(anchor_sents):
    """Use English anchor sentences as control LoRA training data."""
    return list(anchor_sents.values())


def train_lora(model, tokenizer, texts, epochs, rank, device):
    """Apply LoRA fine-tuning on given texts. Modifies model in-place."""
    import torch
    from torch.utils.data import Dataset, DataLoader
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    class TextDataset(Dataset):
        def __init__(self, texts, tokenizer, max_length=128):
            self.encodings = tokenizer(
                texts, truncation=True, padding="max_length",
                max_length=max_length, return_tensors="pt"
            )
        def __len__(self):
            return self.encodings["input_ids"].shape[0]
        def __getitem__(self, idx):
            item = {k: v[idx] for k, v in self.encodings.items()}
            item["labels"] = item["input_ids"].clone()
            return item

    dataset    = TextDataset(texts, tokenizer)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    optimizer   = torch.optim.AdamW(model.parameters(), lr=2e-4)
    total_steps = len(dataloader) * epochs
    scheduler   = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps
    )

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in dataloader:
            batch   = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss    = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()
        print(f"  Epoch {epoch+1}/{epochs}  loss={total_loss/len(dataloader):.4f}")

    model.eval()
    return model


def extract_d_en(model, tokenizer, words, sentences, anchor_sents, device):
    """Re-extract d_en for all words using the given model."""
    import torch

    target_words = [w for w in words if w["category"] in ("untranslatable", "control")]
    rows = []

    def embed(sentence, target):
        inputs = tokenizer(sentence, return_tensors="pt",
                           truncation=True, max_length=128)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        hidden = outputs.hidden_states
        toks   = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        tgt    = target.split()[0].lower()
        idxs   = [i for i, t in enumerate(toks)
                  if tgt in t.lower().replace("▁", "").replace("##", "")]
        if not idxs:
            idxs = list(range(1, len(toks) - 1))
        return np.stack([
            hidden[l+1][0, idxs, :].cpu().float().numpy().mean(axis=0)
            for l in range(NUM_LAYERS)
        ])

    for w in target_words:
        word, lang, anchor, category = w["word"], w["lang"], w["anchor"], w["category"]
        key      = (word, lang)
        sents_w  = sentences.get(key, [])
        anc_sent = anchor_sents.get(anchor)
        if not sents_w or not anc_sent:
            continue

        word_embs = [embed(s, word) for s in sents_w]
        word_emb  = np.mean(word_embs, axis=0)
        anc_emb   = embed(anc_sent, anchor)

        for l in range(NUM_LAYERS):
            d = cosine_distance(word_emb[l], anc_emb[l])
            rows.append({
                "word": word, "lang": lang, "anchor": anchor,
                "category": category, "layer": l + 1, "d_en": round(d, 6),
            })

    return rows


def compute_delta(rows, layer):
    by_cat = defaultdict(list)
    for r in rows:
        if int(r["layer"]) == layer:
            by_cat[r["category"]].append(float(r["d_en"]))
    u = by_cat.get("untranslatable", [])
    c = by_cat.get("control", [])
    if not u or not c:
        return None
    return float(np.mean(u) - np.mean(c))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rank",   type=int, default=8)
    parser.add_argument("--layer",  type=int, default=6)
    args = parser.parse_args()

    try:
        from peft import LoraConfig
    except ImportError:
        print("ERROR: peft not installed. Run: uv pip install peft")
        sys.exit(1)

    words        = load_words(os.path.join(DATA_DIR, "words.csv"))
    sentences    = load_sentences(os.path.join(DATA_DIR, "sentences.csv"))
    anchor_sents = load_anchor_sentences(os.path.join(DATA_DIR, "anchor_sentences.csv"))

    en_texts = build_english_training_texts(anchor_sents)
    print(f"English control training texts: {len(en_texts)} anchor sentences")

    if args.dry_run:
        print(f"--dry-run: would fine-tune {LLAMA_MODEL} with LoRA "
              f"(r={args.rank}, {args.epochs} epochs) on {len(en_texts)} English sentences")
        print("  Sample texts:")
        for t in en_texts[:3]:
            print(f"    {t}")
        return

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"\nLoading {LLAMA_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        LLAMA_MODEL,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.eval().to(device)
    print("Model loaded.")

    print(f"\nApplying LoRA (r={args.rank}) and fine-tuning on English sentences "
          f"for {args.epochs} epochs ...")
    model = train_lora(model, tokenizer, en_texts, args.epochs, args.rank, device)

    print("\nRe-extracting d_en with English-LoRA model ...")
    ctrl_rows = extract_d_en(model, tokenizer, words, sentences, anchor_sents, device)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    ctrl_csv = os.path.join(RESULTS_DIR, "lora_control_d_en.csv")
    with open(ctrl_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["word", "lang", "anchor", "category", "layer", "d_en"])
        writer.writeheader()
        writer.writerows(ctrl_rows)
    print(f"Saved {ctrl_csv}")

    # Load baseline and native LoRA for 3-way comparison
    baseline_rows = []
    baseline_path = os.path.join(RESULTS_DIR, f"d_en_{LLAMA_SAFE}.csv")
    if os.path.exists(baseline_path):
        with open(baseline_path, encoding="utf-8") as f:
            baseline_rows = list(csv.DictReader(f))

    native_rows = []
    native_path = os.path.join(RESULTS_DIR, "lora_d_en.csv")
    if os.path.exists(native_path):
        with open(native_path, encoding="utf-8") as f:
            native_rows = list(csv.DictReader(f))

    comparison = []
    for l in range(1, NUM_LAYERS + 1):
        d_base   = compute_delta(baseline_rows, l)
        d_native = compute_delta(native_rows,   l)
        d_ctrl   = compute_delta(ctrl_rows,     l)
        comparison.append({
            "layer":        l,
            "delta_base":   round(d_base,   6) if d_base   is not None else "",
            "delta_native": round(d_native, 6) if d_native is not None else "",
            "delta_en_ctrl":round(d_ctrl,   6) if d_ctrl   is not None else "",
        })

    comp_path = os.path.join(RESULTS_DIR, "lora_control_delta_comparison.csv")
    with open(comp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["layer", "delta_base", "delta_native", "delta_en_ctrl"])
        writer.writeheader()
        writer.writerows(comparison)
    print(f"Saved {comp_path}")

    # Summary at reference layer
    ref = next((r for r in comparison if r["layer"] == args.layer), None)
    if ref:
        print(f"\n{'='*60}")
        print(f"3-way LoRA comparison at L{args.layer}:")
        if ref["delta_base"]:
            print(f"  Baseline:        {float(ref['delta_base']):+.4f}")
        if ref["delta_native"]:
            print(f"  Native LoRA:     {float(ref['delta_native']):+.4f}")
        if ref["delta_en_ctrl"]:
            print(f"  English LoRA:    {float(ref['delta_en_ctrl']):+.4f}")
        if ref["delta_native"] and ref["delta_en_ctrl"]:
            native_imp = float(ref["delta_native"]) - float(ref["delta_base"])
            ctrl_imp   = float(ref["delta_en_ctrl"])  - float(ref["delta_base"])
            print(f"\n  Native LoRA Δ improvement:  {native_imp:+.4f}")
            print(f"  English LoRA Δ improvement: {ctrl_imp:+.4f}")
            if abs(native_imp) > abs(ctrl_imp) * 1.5:
                print("  → Native LoRA reduces flattening substantially more.")
                print("    Confirms effect is language-specific, not generic fine-tuning noise.")
            elif abs(ctrl_imp) > abs(native_imp) * 0.8:
                print("  → English LoRA reduces flattening similarly.")
                print("    Effect may be generic domain-adaptation, not language-specific.")
            else:
                print("  → Mixed / inconclusive comparison.")

    # 3-way plot
    layers = [r["layer"] for r in comparison]
    d_base_vals   = [float(r["delta_base"])    if r["delta_base"]    else np.nan for r in comparison]
    d_native_vals = [float(r["delta_native"])  if r["delta_native"]  else np.nan for r in comparison]
    d_ctrl_vals   = [float(r["delta_en_ctrl"]) if r["delta_en_ctrl"] else np.nan for r in comparison]

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(layers, d_base_vals,   label="Baseline Llama-3",
            color="steelblue",   marker="o", markersize=3)
    ax.plot(layers, d_native_vals, label="Native-language LoRA",
            color="crimson",     marker="o", markersize=3)
    ax.plot(layers, d_ctrl_vals,   label="English-anchor LoRA (control)",
            color="darkorange",  marker="o", markersize=3, linestyle="--")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Δ_L (untranslatable − control mean d_en)")
    ax.set_title("LoRA intervention: native vs. English-anchor control\n"
                 "(native LoRA should reduce flattening more if effect is language-specific)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "lora_control.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)

    print("\nLoRA control experiment complete.")


if __name__ == "__main__":
    main()
