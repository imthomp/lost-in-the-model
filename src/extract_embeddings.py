"""
Extract all-layer contextual embeddings for every word in data/words.csv.

For each model (mBERT, XLM-R):
  - Embed each word in its 3 native-language sentences; average → (num_layers, hidden_dim)
  - Embed each English anchor in its sentence → (num_layers, hidden_dim)
  - Compute d_en[layer] = cosine_distance(word_emb[layer], anchor_emb[layer])
  - Save d_en values to results/d_en_{model_name}.csv
  - Save raw embeddings to results/embeddings_{model_name}.npz

Usage:
    python src/extract_embeddings.py [--dry-run] [--model mbert|xlmr|both]

Options:
    --dry-run   Load data, print counts, do NOT load model or extract embeddings.
    --model     Which model(s) to run. Default: both
"""

import argparse
import csv
import os
import sys
import numpy as np
from collections import defaultdict

from target_tokens import anchor_key, encode_with_target, load_spans

# ── Constants ─────────────────────────────────────────────────────────────────

MODEL_CONFIGS = {
    "mbert": {
        "name": "bert-base-multilingual-cased",
        "num_layers": 12,
        "hidden_dim": 768,
        "causal": False,
    },
    "xlmr": {
        "name": "xlm-roberta-large",
        "num_layers": 24,
        "hidden_dim": 1024,
        "causal": False,
    },
    "llama3": {
        "name": "meta-llama/Meta-Llama-3-8B",
        "num_layers": 32,
        "hidden_dim": 4096,
        "causal": True,   # decoder-only: use AutoModelForCausalLM
    },
    "aya": {
        "name": "CohereForAI/aya-expanse-8b",
        "num_layers": 32,
        "hidden_dim": 4096,
        "causal": True,   # decoder-only CohereForCausalLM
    },
    "llama31": {
        "name": "meta-llama/Llama-3.1-8B",
        "num_layers": 32,
        "hidden_dim": 4096,
        "causal": True,   # decoder-only, exact model for Llama-Scope SAEs
    },
    "llama31i": {
        "name": "meta-llama/Llama-3.1-8B-Instruct",
        "num_layers": 32,
        "hidden_dim": 4096,
        "causal": True,   # instruct model = the generator; for behavior<->geometry link
    },
    "mistral": {
        "name": "mistralai/Mistral-7B-v0.1",
        "num_layers": 32,
        "hidden_dim": 4096,
        "causal": True,   # third decoder architecture for generalizability
    },
    "gemma": {
        "name": "google/gemma-7b",
        "num_layers": 28,
        "hidden_dim": 3072,
        "causal": True,   # fourth decoder architecture
    },
    "llama70": {
        "name": "meta-llama/Meta-Llama-3-70B",
        "num_layers": 80,
        "hidden_dim": 8192,
        "causal": True,   # scale check
    },
}

DATA_DIR = "data"
RESULTS_DIR = "results"


# ── Data loading ──────────────────────────────────────────────────────────────

def load_words(path: str) -> list[dict]:
    """Load words.csv → list of dicts."""
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_sentences(path: str) -> dict[tuple, list[tuple[str, str]]]:
    """Load sentences.csv → {(word, lang): [(sent_idx, sentence), ...]}."""
    sents: dict[tuple, list] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            assert None not in row, f"{path}: unquoted comma in row {row}"
            key = (row["word"], row["lang"])
            sents[key].append((row["sent_idx"], row["sentence"]))
    return dict(sents)


def load_anchor_sentences(path: str) -> dict[str, str]:
    """Load anchor_sentences.csv → {anchor_word: english_sentence}."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            assert None not in row, f"{path}: unquoted comma in row {row}"
            assert row["anchor"] not in out, f"duplicate anchor {row['anchor']!r}"
            out[row["anchor"]] = row["sentence"]
    return out


# ── Embedding helpers ─────────────────────────────────────────────────────────

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(1.0 - np.dot(a, b))


def embed_in_context(model, tokenizer, sentence: str, span: tuple[int, int],
                     device, num_layers: int) -> np.ndarray:
    """Return (num_layers, hidden_dim): mean over the target word's own subword tokens.

    `span` is the word's character span in the NFC sentence (data/target_spans.csv).
    Raises if no token overlaps it; there is no whole-sentence fallback.
    """
    import torch
    inputs, target_indices = encode_with_target(tokenizer, sentence, span)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    hidden_states = outputs.hidden_states  # tuple of (1, seq_len, hidden_dim), len = num_layers+1

    return np.stack([
        hidden_states[layer + 1][0, target_indices, :].cpu().numpy().mean(axis=0)
        for layer in range(num_layers)
    ])  # (num_layers, hidden_dim)


def get_word_embedding(model, tokenizer, sentences, word: str, lang: str, source: str,
                       spans: dict, device, num_layers: int) -> np.ndarray:
    """Average embeddings across the word's sentences → (num_layers, hidden_dim)."""
    embs = [
        embed_in_context(model, tokenizer, s, spans[(source, word, lang, str(si))],
                         device, num_layers)
        for si, s in sentences
    ]
    return np.mean(embs, axis=0)


# ── Main extraction ───────────────────────────────────────────────────────────

def run_extraction(model_key: str, words: list[dict], sentences: dict,
                   anchor_sentences: dict, source: str = "sentences") -> tuple[list[dict], dict]:
    """
    Extract d_en values and raw embeddings for one model.

    Returns:
        d_en_rows: list of dicts for d_en CSV output
        raw_embs:  dict mapping (word, lang) → np.ndarray (num_layers, hidden_dim)
    """
    import torch
    from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

    spans = load_spans()
    cfg = MODEL_CONFIGS[model_key]
    model_name = cfg["name"]
    num_layers = cfg["num_layers"]
    is_causal = cfg.get("causal", False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[{model_key}] Device: {device}")
    print(f"[{model_key}] Loading {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    # Llama-3 tokenizer has no pad token by default; set it to eos
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Models too large for one GPU (e.g. 70B) shard across visible GPUs with
    # device_map="auto"; inputs then go to cuda:0 and hidden states are moved to
    # CPU per layer downstream, so the rest of the pipeline is unchanged.
    big = cfg.get("num_layers", 0) >= 80
    if is_causal:
        model_obj = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            local_files_only=True,
            device_map="auto" if big else None,
        )
    else:
        model_obj = AutoModel.from_pretrained(model_name, local_files_only=True)
    if big:
        device = torch.device("cuda:0")
        model_obj.eval()
    else:
        model_obj.eval().to(device)
    print(f"[{model_key}] Model loaded.")

    # Filter words for this model
    if model_key == "mbert":
        word_list = [w for w in words if w.get("mbert_ok", "1") == "1"]
        print(f"[{model_key}] Processing {len(word_list)} words (mbert_ok=1)")
    else:
        # XLM-R and Llama-3 handle all languages
        word_list = words
        print(f"[{model_key}] Processing {len(word_list)} words (all languages)")

    # Pre-compute anchor embeddings (only those needed for this word list)
    needed_anchors = set(w["anchor"] for w in word_list)
    print(f"[{model_key}] Pre-computing {len(needed_anchors)} anchor embeddings ...")
    anchor_embs: dict[str, np.ndarray] = {}
    for anchor in sorted(needed_anchors):
        if anchor not in anchor_sentences:
            print(f"  WARNING: no sentence for anchor '{anchor}', skipping")
            continue
        anchor_embs[anchor] = embed_in_context(
            model_obj, tokenizer, anchor_sentences[anchor], spans[anchor_key(anchor)],
            device, num_layers
        )

    # Extract word embeddings and compute d_en
    d_en_rows = []
    raw_embs = {}
    total = len(word_list)

    for idx, word_row in enumerate(word_list):
        word = word_row["word"]
        lang = word_row["lang"]
        anchor = word_row["anchor"]
        category = word_row["category"]
        key = (word, lang)

        if key not in sentences:
            print(f"  WARNING: no sentences for ({word}, {lang}), skipping")
            continue
        if anchor not in anchor_embs:
            print(f"  WARNING: no anchor embedding for '{anchor}', skipping ({word})")
            continue

        word_sents = sentences[key]
        word_emb = get_word_embedding(
            model_obj, tokenizer, word_sents, word, lang, source, spans, device, num_layers
        )  # (num_layers, hidden_dim)
        raw_embs[key] = word_emb

        anc_emb = anchor_embs[anchor]
        for layer in range(num_layers):
            d = cosine_distance(word_emb[layer], anc_emb[layer])
            d_en_rows.append({
                "word":     word,
                "lang":     lang,
                "anchor":   anchor,
                "category": category,
                "model":    model_name,
                "layer":    layer + 1,
                "d_en":     round(d, 6),
            })

        if (idx + 1) % 10 == 0 or (idx + 1) == total:
            print(f"  [{model_key}] {idx + 1}/{total} words done")

    return d_en_rows, raw_embs, anchor_embs


def save_results(model_key: str, d_en_rows: list[dict], raw_embs: dict,
                 anchor_embs: dict = None, out_prefix: str = None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    model_name = MODEL_CONFIGS[model_key]["name"]
    safe_name = model_name.replace("/", "_")
    prefix = f"{out_prefix}_" if out_prefix else ""

    # d_en CSV
    csv_path = os.path.join(RESULTS_DIR, f"d_en_{prefix}{safe_name}.csv")
    if d_en_rows:
        fieldnames = ["word", "lang", "anchor", "category", "model", "layer", "d_en"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(d_en_rows)
        print(f"[{model_key}] Saved {len(d_en_rows)} rows to {csv_path}")

    # raw word embeddings .npz
    npz_path = os.path.join(RESULTS_DIR, f"embeddings_{prefix}{safe_name}.npz")
    if raw_embs:
        np.savez_compressed(
            npz_path,
            **{f"{w}__{l}": arr for (w, l), arr in raw_embs.items()}
        )
        print(f"[{model_key}] Saved {len(raw_embs)} embeddings to {npz_path}")

    # anchor embeddings .npz  (keyed by anchor word, used for probe ablation)
    if anchor_embs:
        anc_path = os.path.join(RESULTS_DIR, f"embeddings_anchors_{prefix}{safe_name}.npz")
        np.savez_compressed(
            anc_path,
            **{anchor: arr for anchor, arr in anchor_embs.items()}
        )
        print(f"[{model_key}] Saved {len(anchor_embs)} anchor embeddings to {anc_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Extract mBERT/XLM-R/Llama-3 embeddings.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Load data and print counts only; do not run model.")
    parser.add_argument("--model", choices=["mbert", "xlmr", "llama3", "aya", "llama31", "llama31i", "mistral", "gemma", "llama70", "both", "all"],
                        default="both",
                        help="Which model(s) to run. 'both'=mbert+xlmr, 'all'=all five. (default: both)")
    parser.add_argument("--words-file", default=None,
                        help="Override words CSV (default: data/words.csv).")
    parser.add_argument("--sentences-file", default=None,
                        help="Override sentences CSV (default: data/sentences.csv).")
    parser.add_argument("--out-prefix", default=None,
                        help="Prefix for output filenames, e.g. 'chinese' -> "
                             "d_en_chinese_<model>.csv (default: no prefix).")
    args = parser.parse_args()

    # Load data
    words_path   = args.words_file if args.words_file else os.path.join(DATA_DIR, "words.csv")
    sents_path   = args.sentences_file if args.sentences_file else os.path.join(DATA_DIR, "sentences.csv")
    anchors_path = os.path.join(DATA_DIR, "anchor_sentences.csv")

    for p in [words_path, sents_path, anchors_path]:
        if not os.path.exists(p):
            print(f"ERROR: {p} not found. Run src/build_dataset.py first.")
            sys.exit(1)

    words           = load_words(words_path)
    sentences       = load_sentences(sents_path)
    anchor_sentences = load_anchor_sentences(anchors_path)

    # Summary
    from collections import Counter
    cats  = Counter(w["category"] for w in words)
    langs = Counter(w["lang"] for w in words)
    mbert_words = [w for w in words if w.get("mbert_ok", "1") == "1"]
    print(f"Loaded {len(words)} words, {len(sentences)} word-sentence groups, "
          f"{len(anchor_sentences)} anchors")
    print(f"  mbert_ok=1: {len(mbert_words)}  |  XLM-R/decoder: {len(words)}")
    print(f"  Categories: {dict(cats)}")
    print(f"  Languages:  {dict(langs)}")

    if args.dry_run:
        print("\n--dry-run: stopping before model load.")
        return

    # Run extraction
    models_to_run = (["mbert", "xlmr"] if args.model == "both" else
                     ["mbert", "xlmr", "llama3", "aya", "llama31"] if args.model == "all" else
                     [args.model])

    for model_key in models_to_run:
        source = {"sentences.csv": "sentences", "chinese_sentences.csv": "chinese",
                  "register_sentences.csv": "register"}[os.path.basename(sents_path)]
        d_en_rows, raw_embs, anchor_embs = run_extraction(
            model_key, words, sentences, anchor_sentences, source=source
        )
        save_results(model_key, d_en_rows, raw_embs, anchor_embs,
                     out_prefix=args.out_prefix)

    print("\nExtraction complete.")


if __name__ == "__main__":
    main()
