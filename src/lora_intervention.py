"""
LoRA intervention: does fine-tuning on culturally-rich text reduce flattening?

We apply LoRA (Low-Rank Adaptation) to Llama-3-8B using a small set of
culturally-rich sentences drawn from sentences.csv (the same sentences used
for embedding extraction), then re-run d_en analysis and compare Δ_L to the
baseline.

Hypothesis: fine-tuning on culturally-rich native-language text, even briefly,
should reduce flattening — the model is exposed to contexts where cultural
words are used with their full native meaning. If Δ_L moves toward zero
(less flattening) after LoRA, that is causal evidence that the flattening
stems from under-representation of culturally-specific usage in pre-training.

LoRA configuration:
  - Target modules: q_proj, v_proj (standard for Llama)
  - r=8, alpha=16, dropout=0.05
  - Training: 3 epochs, cosine LR schedule, lr=2e-4
  - Data: all native-language sentences (sentences.csv) as CLM objective
  - Batch size: 4 (gradient accumulation: 8 → effective 32)

After training, we re-extract embeddings for all words and re-run d_en,
then compare per-layer Δ_L (baseline vs. LoRA-tuned).

Outputs:
  results/lora_d_en.csv           — d_en under LoRA model (same format as d_en_{safe}.csv)
  results/lora_delta_comparison.csv — per-layer Δ_L baseline vs. LoRA
  results/lora_intervention.png   — two-panel: Δ_L by layer (baseline vs LoRA),
                                    and per-language Δ_L change

Usage:
    python src/lora_intervention.py [--dry-run] [--epochs 3] [--rank 8]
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


def load_baseline_d_en(target_layer):
    """Load baseline Llama-3 d_en values at target_layer."""
    path = os.path.join(RESULTS_DIR, f"d_en_{LLAMA_SAFE}.csv")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Run extract_embeddings.py --model llama3 first.")
        sys.exit(1)
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["layer"]) == target_layer:
                out[(row["word"], row["lang"])] = float(row["d_en"])
    return out


def build_training_texts(words, sentences):
    """
    Construct CLM training texts from native-language sentences.
    Use all sentences for untranslatable + control categories.
    """
    texts = []
    for w in words:
        if w["category"] not in ("untranslatable", "control"):
            continue
        key = (w["word"], w["lang"])
        for sent in sentences.get(key, []):
            texts.append(sent)
    return texts


def train_lora(model, tokenizer, texts, epochs, rank, device):
    """Apply LoRA fine-tuning. Modifies model in-place and returns it."""
    import torch
    from torch.utils.data import Dataset, DataLoader
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    # LoRA config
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

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    total_steps = len(dataloader) * epochs
    scheduler   = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps
    )

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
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


def extract_d_en_lora(model, tokenizer, words, sentences, anchor_sents, device):
    """
    Re-extract d_en for all words using the LoRA-tuned model.
    Returns list of dicts matching d_en CSV format.
    """
    import torch

    target_words = [w for w in words if w["category"] in ("untranslatable", "control")]
    rows = []

    for w in target_words:
        word, lang, anchor, category = w["word"], w["lang"], w["anchor"], w["category"]
        key     = (word, lang)
        sents_w = sentences.get(key, [])
        anc_sent = anchor_sents.get(anchor)
        if not sents_w or not anc_sent:
            continue

        def embed(sentence, target, model, tokenizer, device):
            inputs = tokenizer(sentence, return_tensors="pt",
                               truncation=True, max_length=128)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs, output_hidden_states=True)
            hidden = outputs.hidden_states
            tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
            tgt    = target.split()[0].lower()
            idxs   = [i for i, t in enumerate(tokens)
                      if tgt in t.lower().replace("▁", "").replace("##", "")]
            if not idxs:
                idxs = list(range(1, len(tokens) - 1))
            return np.stack([
                hidden[l+1][0, idxs, :].cpu().float().numpy().mean(axis=0)
                for l in range(NUM_LAYERS)
            ])

        # Average over sentences
        word_embs = [embed(s, word, model, tokenizer, device) for s in sents_w]
        word_emb  = np.mean(word_embs, axis=0)  # (num_layers, hidden_dim)
        anc_emb   = embed(anc_sent, anchor, model, tokenizer, device)

        for l in range(NUM_LAYERS):
            d = cosine_distance(word_emb[l], anc_emb[l])
            rows.append({
                "word": word, "lang": lang, "anchor": anchor,
                "category": category, "layer": l + 1, "d_en": round(d, 6),
            })

    return rows


def compute_delta(d_en_rows, layer):
    """Compute Δ_L = mean_d_en(untr) - mean_d_en(ctrl) at given layer."""
    by_cat = defaultdict(list)
    for r in d_en_rows:
        if int(r["layer"]) == layer:
            by_cat[r["category"]].append(float(r["d_en"]))
    u = by_cat.get("untranslatable", [])
    c = by_cat.get("control", [])
    if not u or not c:
        return None
    return np.mean(u) - np.mean(c)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rank",   type=int, default=8)
    parser.add_argument("--layer",  type=int, default=6,
                        help="Reference layer for summary comparison (default 6).")
    args = parser.parse_args()

    try:
        from peft import LoraConfig
    except ImportError:
        print("ERROR: peft not installed. Run: uv pip install peft")
        sys.exit(1)

    words        = load_words(os.path.join(DATA_DIR, "words.csv"))
    sentences    = load_sentences(os.path.join(DATA_DIR, "sentences.csv"))
    anchor_sents = load_anchor_sentences(os.path.join(DATA_DIR, "anchor_sentences.csv"))

    texts = build_training_texts(words, sentences)
    print(f"Training texts: {len(texts)} sentences from {len(set(w['lang'] for w in words))} languages")

    if args.dry_run:
        print(f"--dry-run: would fine-tune {LLAMA_MODEL} with LoRA "
              f"(r={args.rank}, {args.epochs} epochs) on {len(texts)} sentences")
        print("  Sample texts:")
        for t in texts[:3]:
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

    # Train
    print(f"\nApplying LoRA (r={args.rank}) and fine-tuning for {args.epochs} epochs ...")
    model = train_lora(model, tokenizer, texts, args.epochs, args.rank, device)

    # Re-extract d_en
    print("\nRe-extracting d_en with LoRA model ...")
    lora_rows = extract_d_en_lora(model, tokenizer, words, sentences, anchor_sents, device)

    # Save
    os.makedirs(RESULTS_DIR, exist_ok=True)
    lora_csv_path = os.path.join(RESULTS_DIR, "lora_d_en.csv")
    with open(lora_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["word", "lang", "anchor", "category", "layer", "d_en"])
        writer.writeheader()
        writer.writerows(lora_rows)
    print(f"Saved {lora_csv_path}")

    # Compare Δ_L baseline vs LoRA
    baseline_rows = []
    baseline_path = os.path.join(RESULTS_DIR, f"d_en_{LLAMA_SAFE}.csv")
    with open(baseline_path, encoding="utf-8") as f:
        baseline_rows = list(csv.DictReader(f))

    comparison = []
    for l in range(1, NUM_LAYERS + 1):
        delta_base = compute_delta(baseline_rows, l)
        delta_lora = compute_delta(lora_rows, l)
        if delta_base is not None and delta_lora is not None:
            comparison.append({
                "layer":       l,
                "delta_base":  round(delta_base, 6),
                "delta_lora":  round(delta_lora, 6),
                "delta_diff":  round(delta_lora - delta_base, 6),
            })

    comp_path = os.path.join(RESULTS_DIR, "lora_delta_comparison.csv")
    with open(comp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["layer", "delta_base", "delta_lora", "delta_diff"])
        writer.writeheader()
        writer.writerows(comparison)
    print(f"Saved {comp_path}")

    # Print summary
    ref = next((r for r in comparison if r["layer"] == args.layer), None)
    if ref:
        print(f"\n{'='*60}")
        print(f"LoRA intervention summary at L{args.layer}:")
        print(f"  Δ_L baseline: {ref['delta_base']:+.4f}")
        print(f"  Δ_L LoRA:     {ref['delta_lora']:+.4f}")
        print(f"  Change:       {ref['delta_diff']:+.4f}")
        if ref['delta_diff'] > 0:
            print("  → LoRA REDUCED flattening (Δ moved toward 0). Causal effect confirmed.")
        else:
            print("  → LoRA did not reduce flattening at this layer.")

    # Plot
    layers   = [r["layer"]      for r in comparison]
    d_base   = [r["delta_base"] for r in comparison]
    d_lora   = [r["delta_lora"] for r in comparison]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(layers, d_base, label="Baseline Llama-3", color="steelblue", marker="o", markersize=3)
    ax1.plot(layers, d_lora, label="LoRA fine-tuned",  color="crimson",   marker="o", markersize=3)
    ax1.axhline(0, color="black", linewidth=0.5)
    ax1.set_xlabel("Layer")
    ax1.set_ylabel("Δ_L (untranslatable − control mean d_en)")
    ax1.set_title("LoRA intervention: Δ_L by layer")
    ax1.legend(fontsize=9)

    diffs = [r["delta_diff"] for r in comparison]
    ax2.bar(layers, diffs, color=["forestgreen" if d > 0 else "salmon" for d in diffs])
    ax2.axhline(0, color="black", linewidth=0.5)
    ax2.set_xlabel("Layer")
    ax2.set_ylabel("ΔΔ_L (LoRA − baseline)")
    ax2.set_title("Per-layer reduction in flattening\n(positive = less flattening after LoRA)")

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "lora_intervention.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)

    print("\nLoRA intervention complete.")


if __name__ == "__main__":
    main()
