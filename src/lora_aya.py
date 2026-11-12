"""
LoRA intervention on Aya Expanse 8B.

Mirrors lora_intervention.py but targets Aya Expanse 8B instead of Llama-3.
Aya already shows positive Δ_L (untranslatables FARTHER from English anchors)
due to its multilingual-balanced training. If fine-tuning on native-language
text pushes Δ_L even more positive, that is causal evidence that native-text
exposure is a mechanism for maintaining cultural distinctiveness in the
representation space — the mirror image of the Llama-3 result.

Prediction:
  - If Aya's positive Δ increases after native LoRA → native text reinforces
    cultural distinctiveness. Directly mirrors Llama-3 result (negative Δ
    becomes less negative after native LoRA).
  - If Aya's Δ is unchanged → the effect is already maxed out; native text
    has no additional leverage on an already-multilingual model.
  - If Aya's Δ decreases → fine-tuning disrupts the multilingual geometry
    (surprising and informative about limits of LoRA intervention).

LoRA config: r=8, alpha=16, q_proj + v_proj (same as lora_intervention.py).

Outputs:
  results/lora_aya_d_en.csv              — d_en under Aya-LoRA
  results/lora_aya_delta_comparison.csv  — per-layer Δ_L: baseline vs. LoRA
  results/lora_aya.png                   — Δ_L by layer comparison

Usage:
    python src/lora_aya.py [--dry-run] [--epochs 3] [--rank 8] [--layer 6]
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

AYA_MODEL  = "CohereForAI/aya-expanse-8b"
AYA_SAFE   = "CohereForAI_aya-expanse-8b"
NUM_LAYERS = 32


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
    with open(path, encoding="utf-8") as f:
        return {row["anchor"]: row["sentence"] for row in csv.DictReader(f)}


def build_training_texts(words, sentences):
    texts = []
    for w in words:
        if w["category"] not in ("untranslatable", "control"):
            continue
        for sent in sentences.get((w["word"], w["lang"]), []):
            texts.append(sent)
    return texts


def train_lora(model, tokenizer, texts, epochs, rank, device):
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
        sents_w  = sentences.get((word, lang), [])
        anc_sent = anchor_sents.get(anchor)
        if not sents_w or not anc_sent:
            continue
        word_embs = [embed(s, word) for s in sents_w]
        word_emb  = np.mean(word_embs, axis=0)
        anc_emb   = embed(anc_sent, anchor)
        for l in range(NUM_LAYERS):
            d = cosine_distance(word_emb[l], anc_emb[l])
            rows.append({"word": word, "lang": lang, "anchor": anchor,
                         "category": category, "layer": l + 1, "d_en": round(d, 6)})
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

    texts = build_training_texts(words, sentences)
    print(f"Training texts: {len(texts)} native-language sentences")

    if args.dry_run:
        print(f"--dry-run: would fine-tune {AYA_MODEL} with LoRA "
              f"(r={args.rank}, {args.epochs} epochs) on {len(texts)} sentences")
        for t in texts[:3]:
            print(f"  {t}")
        return

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"\nLoading {AYA_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(AYA_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        AYA_MODEL,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.eval().to(device)
    print("Model loaded.")

    print(f"\nApplying LoRA (r={args.rank}) and fine-tuning for {args.epochs} epochs ...")
    model = train_lora(model, tokenizer, texts, args.epochs, args.rank, device)

    print("\nRe-extracting d_en with Aya-LoRA model ...")
    lora_rows = extract_d_en(model, tokenizer, words, sentences, anchor_sents, device)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    lora_csv = os.path.join(RESULTS_DIR, "lora_aya_d_en.csv")
    with open(lora_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["word", "lang", "anchor", "category", "layer", "d_en"])
        writer.writeheader()
        writer.writerows(lora_rows)
    print(f"Saved {lora_csv}")

    # Load Aya baseline for comparison
    baseline_path = os.path.join(RESULTS_DIR, f"d_en_{AYA_SAFE}.csv")
    baseline_rows = []
    if os.path.exists(baseline_path):
        with open(baseline_path, encoding="utf-8") as f:
            baseline_rows = list(csv.DictReader(f))

    comparison = []
    for l in range(1, NUM_LAYERS + 1):
        d_base = compute_delta(baseline_rows, l)
        d_lora = compute_delta(lora_rows, l)
        if d_base is not None and d_lora is not None:
            comparison.append({
                "layer":      l,
                "delta_base": round(d_base, 6),
                "delta_lora": round(d_lora, 6),
                "delta_diff": round(d_lora - d_base, 6),
            })

    comp_path = os.path.join(RESULTS_DIR, "lora_aya_delta_comparison.csv")
    with open(comp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["layer", "delta_base", "delta_lora", "delta_diff"])
        writer.writeheader()
        writer.writerows(comparison)
    print(f"Saved {comp_path}")

    ref = next((r for r in comparison if r["layer"] == args.layer), None)
    if ref:
        print(f"\n{'='*60}")
        print(f"Aya LoRA intervention at L{args.layer}:")
        print(f"  Baseline Δ_L: {ref['delta_base']:+.4f}")
        print(f"  LoRA Δ_L:     {ref['delta_lora']:+.4f}")
        print(f"  Change:       {ref['delta_diff']:+.4f}")
        if ref['delta_diff'] > 0:
            print("  → LoRA INCREASED positive Δ (untranslatables even more distinct).")
            print("    Native text reinforces cultural distinctiveness in Aya.")
        elif ref['delta_diff'] < -0.005:
            print("  → LoRA DECREASED Δ (disrupted multilingual geometry).")
        else:
            print("  → Δ approximately unchanged — Aya already at ceiling.")

    # Plot
    layers   = [r["layer"]      for r in comparison]
    d_base   = [r["delta_base"] for r in comparison]
    d_lora   = [r["delta_lora"] for r in comparison]
    diffs    = [r["delta_diff"] for r in comparison]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(layers, d_base, label="Baseline Aya Expanse",
             color="crimson",    marker="o", markersize=3)
    ax1.plot(layers, d_lora, label="Native-LoRA fine-tuned",
             color="darkorange", marker="o", markersize=3, linestyle="--")
    ax1.axhline(0, color="black", linewidth=0.5)
    ax1.set_xlabel("Layer")
    ax1.set_ylabel("Δ_L (untranslatable − control mean d_en)")
    ax1.set_title("LoRA on Aya Expanse 8B: Δ_L by layer\n"
                  "(positive = untranslatables farther from English — anti-flattening)")
    ax1.legend(fontsize=9)

    ax2.bar(layers, diffs,
            color=["forestgreen" if d > 0 else "salmon" for d in diffs])
    ax2.axhline(0, color="black", linewidth=0.5)
    ax2.set_xlabel("Layer")
    ax2.set_ylabel("ΔΔ_L (LoRA − baseline)")
    ax2.set_title("Per-layer change after native LoRA\n"
                  "(positive = more anti-flattening)")

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "lora_aya.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)

    print("\nAya LoRA intervention complete.")


if __name__ == "__main__":
    main()
