"""
Monolingual model comparison: does multilingual training cause flattening?

For each language with a good monolingual BERT model, compute Δ_L
(mean_d_en_untranslatable − mean_d_en_control) using:
  (a) the monolingual model (no English co-training pressure)
  (b) mBERT (multilingual, English-dominant)

If multilingual training causes flattening, the monolingual model should
show Δ_L closer to 0 (or positive) while mBERT shows Δ_L < 0.

Both models embed the native word AND the English anchor word — the
comparison is within each model's own embedding space, so raw d_en
scales are not compared across models, only the sign and magnitude of Δ_L.

Languages covered (chosen for model availability and ≥4 words/category):
  pt  → neuralmind/bert-base-portuguese-cased      (BERTimbau)
  fr  → camembert-base
  de  → dbmdz/bert-base-german-cased
  nl  → GroNLP/bert-base-dutch-cased
  fi  → TurkuNLP/bert-base-finnish-cased-v1
  ru  → DeepPavlov/rubert-base-cased
  es  → dccuchile/bert-base-spanish-wwm-cased
  da  → Maltehb/danish-bert-botxo
  it  → dbmdz/bert-base-italian-cased
  no  → NbAiLab/nb-bert-base

Outputs:
  results/monolingual_compare.csv
  results/monolingual_compare.png  — grouped bar chart, Δ_L by language,
                                     mBERT vs. monolingual side-by-side

Usage:
    python src/monolingual_compare.py [--layer 6] [--dry-run]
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

# Monolingual models for each language (all encoder, BERT-base scale)
MONO_MODELS = {
    "pt": "neuralmind/bert-base-portuguese-cased",
    "fr": "camembert-base",
    "de": "dbmdz/bert-base-german-cased",
    "nl": "GroNLP/bert-base-dutch-cased",
    "fi": "TurkuNLP/bert-base-finnish-cased-v1",
    "ru": "DeepPavlov/rubert-base-cased",
    "es": "dccuchile/bert-base-spanish-wwm-cased",
    "da": "Maltehb/danish-bert-botxo",
    "it": "dbmdz/bert-base-italian-cased",
    "no": "NbAiLab/nb-bert-base",
}

MBERT_SAFE = "bert-base-multilingual-cased"


def cosine_distance(a, b):
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(1.0 - np.dot(a, b))


def load_words():
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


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


def load_mbert_delta(layer):
    """Load per-language Δ_L from existing mBERT d_en CSV."""
    path = os.path.join(RESULTS_DIR, f"d_en_{MBERT_SAFE}.csv")
    words_meta = {(r["word"], r["lang"]): r["category"]
                  for r in csv.DictReader(open(os.path.join(DATA_DIR, "words.csv")))}
    by_lang_cat = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) != layer:
                continue
            cat = words_meta.get((r["word"], r["lang"]))
            if cat in ("untranslatable", "control"):
                by_lang_cat[r["lang"]][cat].append(float(r["d_en"]))
    deltas = {}
    for lang, cats in by_lang_cat.items():
        u = cats.get("untranslatable", [])
        c = cats.get("control", [])
        if len(u) >= 2 and len(c) >= 2:
            deltas[lang] = (np.mean(u) - np.mean(c), len(u), len(c))
    return deltas


def embed_word(model, tokenizer, sentence, word, device, num_layers):
    import torch
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    tokens  = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    w_lower = word.split()[0].lower()
    indices = [i for i, t in enumerate(tokens)
               if w_lower in t.lower().replace("##", "").replace("▁", "")]
    if not indices:
        indices = list(range(1, len(tokens) - 1))
    return np.stack([
        outputs.hidden_states[l+1][0, indices, :].cpu().float().numpy().mean(axis=0)
        for l in range(num_layers)
    ])


def compute_delta_for_model(model_name, lang, target_words, sentences,
                             anchor_sents, layer, device):
    """
    Load model, compute d_en for all target words in `lang`, return Δ_L.
    Returns (delta, n_untr, n_ctrl) or None on failure.
    """
    import torch
    from transformers import AutoTokenizer, AutoModel

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model_obj = AutoModel.from_pretrained(model_name)
        model_obj.eval().to(device)
        num_layers = model_obj.config.num_hidden_layers
    except Exception as e:
        print(f"  ERROR loading {model_name}: {e}")
        return None

    by_cat = defaultdict(list)
    for w in target_words:
        if w["lang"] != lang:
            continue
        word, anchor, category = w["word"], w["anchor"], w["category"]
        native_sent = sentences.get((word, lang))
        anchor_sent = anchor_sents.get(anchor)
        if not native_sent or not anchor_sent:
            continue
        try:
            word_emb = embed_word(model_obj, tokenizer, native_sent, word,
                                   device, num_layers)
            anc_emb  = embed_word(model_obj, tokenizer, anchor_sent, anchor,
                                   device, num_layers)
            layer_idx = min(layer - 1, num_layers - 1)
            d = cosine_distance(word_emb[layer_idx], anc_emb[layer_idx])
            by_cat[category].append(d)
        except Exception as e:
            print(f"    WARNING: {word}({lang}) failed: {e}")

    del model_obj
    import gc
    gc.collect()
    if device.type == "cuda":
        import torch
        torch.cuda.empty_cache()

    u = by_cat.get("untranslatable", [])
    c = by_cat.get("control", [])
    if len(u) < 2 or len(c) < 2:
        return None
    return np.mean(u) - np.mean(c), len(u), len(c)


def run_monolingual_compare(layer, dry_run):
    import torch

    words        = load_words()
    sentences    = load_sentences()
    anchor_sents = load_anchor_sentences()
    target_words = [w for w in words if w["category"] in ("untranslatable", "control")]
    mbert_deltas = load_mbert_delta(layer)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Only process languages that appear in MONO_MODELS AND have mBERT delta
    langs = sorted(lang for lang in MONO_MODELS if lang in mbert_deltas)
    print(f"Languages to process: {langs}")

    if dry_run:
        print(f"\n--dry-run: would load {len(langs)} monolingual models")
        for lang in langs:
            n_words = sum(1 for w in target_words if w["lang"] == lang)
            mb_d = mbert_deltas[lang][0]
            print(f"  {lang}: {MONO_MODELS[lang]}  n_words={n_words}  mBERT_Δ={mb_d:.4f}")
        return []

    rows = []
    for lang in langs:
        model_name = MONO_MODELS[lang]
        print(f"\n[{lang}] Loading {model_name} ...")
        result = compute_delta_for_model(
            model_name, lang, target_words, sentences, anchor_sents, layer, device)

        if result is None:
            print(f"  Skipping {lang} — insufficient data or model error")
            continue

        mono_delta, n_u, n_c = result
        mb_delta = mbert_deltas[lang][0]

        rows.append({
            "lang":          lang,
            "mono_model":    model_name,
            "mbert_delta":   round(mb_delta,    6),
            "mono_delta":    round(mono_delta,   6),
            "delta_diff":    round(mono_delta - mb_delta, 6),
            "n_untr":        n_u,
            "n_ctrl":        n_c,
            "layer":         layer,
        })

        direction = "✓ LESS flattened" if mono_delta > mb_delta else "✗ MORE flattened"
        print(f"  {lang}: mBERT Δ={mb_delta:+.4f}  mono Δ={mono_delta:+.4f}  {direction}")

    return rows


def print_summary(rows):
    if not rows:
        return
    less_flat = sum(1 for r in rows if r["mono_delta"] > r["mbert_delta"])
    print(f"\n{'='*60}")
    print(f"Monolingual vs. mBERT: {less_flat}/{len(rows)} languages show "
          f"less flattening under monolingual model")
    diffs = [r["delta_diff"] for r in rows]
    print(f"Mean Δ_L improvement (mono − mBERT): {np.mean(diffs):+.4f}")
    if less_flat > len(rows) * 0.6:
        print("→ Monolingual models show systematically less flattening.")
        print("  This implicates multilingual co-training as the mechanism.")
    else:
        print("→ Mixed results across languages.")
    print()
    for r in sorted(rows, key=lambda x: x["delta_diff"], reverse=True):
        print(f"  {r['lang']}: mBERT={r['mbert_delta']:+.4f}  "
              f"mono={r['mono_delta']:+.4f}  diff={r['delta_diff']:+.4f}")


def save_csv(rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "monolingual_compare.csv")
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["lang", "mono_model", "mbert_delta", "mono_delta",
                           "delta_diff", "n_untr", "n_ctrl", "layer"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def save_plot(rows, layer):
    if not rows:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)

    rows_sorted = sorted(rows, key=lambda r: r["mbert_delta"])
    langs       = [r["lang"]        for r in rows_sorted]
    mbert_vals  = [r["mbert_delta"] for r in rows_sorted]
    mono_vals   = [r["mono_delta"]  for r in rows_sorted]

    x     = np.arange(len(langs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, len(langs) * 0.9), 5))
    ax.bar(x - width/2, mbert_vals, width, label="mBERT (multilingual)",
           color="steelblue", alpha=0.8)
    ax.bar(x + width/2, mono_vals,  width, label="Monolingual BERT",
           color="crimson", alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(langs, fontsize=10)
    ax.set_ylabel(f"Δ_L at L{layer} (untranslatable − control mean d_en)")
    ax.set_title("Monolingual vs. mBERT: flattening by language\n"
                 "(negative = untranslatables closer to English than controls)")
    ax.legend(fontsize=9)
    ax.set_ylim(min(mbert_vals + mono_vals) - 0.02,
                max(mbert_vals + mono_vals) + 0.02)

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "monolingual_compare.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer",   type=int,  default=6)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = run_monolingual_compare(args.layer, args.dry_run)
    if rows:
        print_summary(rows)
        save_csv(rows)
        save_plot(rows, args.layer)

    print("\nMonolingual comparison complete.")


if __name__ == "__main__":
    main()
