"""
Activation patching pipeline for RQ2: does the model route untranslatable
words through English (high-resource) representations internally?

Protocol per word (untranslatable + control):
  1. Capture phase  — run forward pass on English anchor sentence; record hidden
                      states at anchor word token positions at every layer.
  2. Baseline       — look up final-layer d_en from d_en_{model}.csv (pre-computed).
  3. Patch loop     — for each layer l:
       • hook replaces hidden states at target word token positions with
         captured English anchor activations at layer l
       • run forward pass on native-language sentence with hook active
       • extract final-layer embedding of target word
       • patch_effect = baseline_d_en - patched_d_en
         (positive → patching English pulls word closer to English anchor)
       • hook removed in finally block to prevent memory leaks

Usage:
    python src/patch.py [--dry-run] [--model mbert|xlmr|both] [--layer 6]

Options:
    --dry-run   Load data and print counts; do NOT load model or run patches.
    --model     Which model(s) to run. Default: both
    --layer     Layer to highlight in summary printout (1-indexed). Default: 6
"""

import argparse
import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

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
        "causal": True,
    },
    "aya": {
        "name": "CohereForAI/aya-expanse-8b",
        "num_layers": 32,
        "hidden_dim": 4096,
        "causal": True,   # CohereForCausalLM inherits LlamaForCausalLM structure
    },
}

MODEL_SAFE_NAMES = {
    "mbert":  "bert-base-multilingual-cased",
    "xlmr":   "xlm-roberta-large",
    "llama3": "meta-llama/Meta-Llama-3-8B",
    "aya":    "CohereForAI/aya-expanse-8b",
}

DATA_DIR    = "data"
RESULTS_DIR = "results"

# Language family groupings (from cross_lingual.py)
LANG_FAMILIES = {
    "Germanic": ["de", "da", "nl", "no"],
    "Romance":  ["pt", "fr", "es", "it"],
    "Celtic":   ["cy"],
    "Slavic":   ["ru"],
    "Uralic":   ["fi"],
    "CJK":      ["ja", "ko"],
    "Turkic":   ["tr"],
}
LANG_TO_FAMILY = {lang: fam for fam, langs in LANG_FAMILIES.items() for lang in langs}

# Patch only these categories (others don't have a native-language sentence to patch)
PATCH_CATEGORIES = {"untranslatable", "control"}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_words(path: str) -> list[dict]:
    """Load words.csv → list of dicts."""
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_sentences(path: str) -> dict[tuple, list[str]]:
    """Load sentences.csv → {(word, lang): [sent0, sent1, sent2]}."""
    sents: dict[tuple, list[str]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["word"], row["lang"])
            sents[key].append(row["sentence"])
    return dict(sents)


def load_anchor_sentences(path: str) -> dict[str, str]:
    """Load anchor_sentences.csv → {anchor_word: english_sentence}."""
    with open(path, encoding="utf-8") as f:
        return {row["anchor"]: row["sentence"] for row in csv.DictReader(f)}


def load_d_en_csv(model_key: str) -> dict[tuple, float]:
    """
    Load d_en_{model}.csv → {(word, lang, layer_int): d_en}.
    Layers are 1-indexed in the CSV (1..12 or 1..24).
    """
    safe = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    path = os.path.join(RESULTS_DIR, f"d_en_{safe}.csv")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Run src/extract_embeddings.py first.")
        sys.exit(1)
    lookup = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["word"], row["lang"], int(row["layer"]))
            lookup[key] = float(row["d_en"])
    return lookup


# ── Utilities ─────────────────────────────────────────────────────────────────

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(1.0 - np.dot(a, b))


def find_target_indices(tokens: list[str], word: str) -> list[int]:
    """
    Find subword token indices matching the target word (or its first token for
    multi-word entries like 'vergüenza ajena' — same behavior as extract_embeddings.py).
    Strips WordPiece '##' and SentencePiece '▁' prefixes before matching.
    Falls back to all non-special tokens if no match found (same as extract_embeddings.py).
    """
    first_token = word.split()[0].lower()
    indices = [
        i for i, t in enumerate(tokens)
        if first_token in t.lower().replace("##", "").replace("▁", "")
    ]
    if not indices:
        # Fallback: use all non-special tokens (consistent with extract_embeddings.py)
        indices = list(range(1, len(tokens) - 1))
    return indices


def get_layer_module(model, model_key: str, layer: int):
    """Return the nn.Module for transformer layer `layer` (0-indexed)."""
    if model_key in ("mbert", "xlmr"):
        return model.encoder.layer[layer]
    elif model_key in ("llama3", "aya"):
        # LlamaForCausalLM / CohereForCausalLM: model.model.layers[layer]
        return model.model.layers[layer]
    else:
        raise ValueError(f"Unknown model_key: {model_key!r}")


# ── Core patching machinery ───────────────────────────────────────────────────

def capture_anchor_states(model, tokenizer, sentence: str, anchor_word: str,
                           device, num_layers: int) -> dict[int, np.ndarray]:
    """
    Run forward pass on the English anchor sentence.

    Returns:
        dict mapping layer (0-indexed) → ndarray (n_anchor_tokens, hidden_dim)
        of the anchor word's token hidden states at every transformer layer.

    Note: outputs.hidden_states[0] is the embedding layer;
          transformer layer l (0-indexed) = outputs.hidden_states[l+1].
    """
    import torch
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    tokens  = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    indices = find_target_indices(tokens, anchor_word)
    if not indices:
        indices = list(range(1, len(tokens) - 1))  # fallback: all non-special tokens

    states = {}
    for l in range(num_layers):
        hs = outputs.hidden_states[l + 1]          # (1, seq_len, hidden_dim)
        states[l] = hs[0, indices, :].cpu().numpy()  # (n_tokens, hidden_dim)
    return states


def patch_and_run(model, tokenizer, model_key: str,
                  sentence: str, target_word: str,
                  anchor_states: dict[int, np.ndarray],
                  patch_layer: int, device, num_layers: int) -> np.ndarray:
    """
    Run a patched forward pass on the native-language sentence.

    At `patch_layer`, the hook replaces hidden states at the target word's token
    positions with the mean of the English anchor's token states at that layer.
    All other layers are unmodified.

    Returns:
        ndarray (hidden_dim,) — final-layer mean embedding of target word.
    """
    import torch

    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    tokens  = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    target_indices = find_target_indices(tokens, target_word)
    if not target_indices:
        # Cannot patch: no matching tokens found
        return None

    # Mean of anchor states at patch_layer → (hidden_dim,) replacement vector
    anchor_vec    = anchor_states[patch_layer].mean(axis=0)
    anchor_tensor = torch.tensor(anchor_vec, dtype=torch.float32, device=device)

    def _patch_hidden(hidden: "torch.Tensor") -> "torch.Tensor":
        """Patch target token positions in-place; handles 2D or 3D hidden tensors."""
        h = hidden.clone()
        if h.dim() == 3:          # (batch, seq_len, hidden_dim)
            for idx in target_indices:
                h[0, idx, :] = anchor_tensor
        else:                      # (seq_len, hidden_dim) — newer transformers layer API
            for idx in target_indices:
                h[idx, :] = anchor_tensor
        return h

    def hook_fn(module, input, output):
        # Newer transformers versions return the hidden tensor directly;
        # older versions return a tuple (hidden_states, [attention, ...]).
        if isinstance(output, torch.Tensor):
            return _patch_hidden(output)
        else:
            return (_patch_hidden(output[0]),) + output[1:]

    handle = get_layer_module(model, model_key, patch_layer).register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
    finally:
        handle.remove()  # guaranteed removal even on OOM or tokenization errors

    final_hidden = outputs.hidden_states[-1]  # (1, seq_len, hidden_dim)
    patched_emb  = final_hidden[0, target_indices, :].mean(dim=0).cpu().numpy()
    return patched_emb


# ── Main experiment loop ───────────────────────────────────────────────────────

def run_patching(model_key: str, words: list[dict], sentences: dict,
                 anchor_sentences: dict, d_en_lookup: dict) -> list[dict]:
    """
    Run the activation patching experiment for one model.

    For each untranslatable and control word:
      - Capture English anchor activations at every layer (sent_idx=0 only;
        single sentence for runtime tractability — 3-sentence averaging is a
        future sensitivity check)
      - For each layer l, patch and compute patch_effect = baseline_d_en - patched_d_en

    Returns list of row dicts for the output CSV.
    """
    import torch
    from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

    cfg        = MODEL_CONFIGS[model_key]
    model_name = cfg["name"]
    num_layers = cfg["num_layers"]
    is_causal  = cfg.get("causal", False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[{model_key}] Device: {device}")
    print(f"[{model_key}] Loading {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if is_causal:
        model_obj = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
    else:
        model_obj = AutoModel.from_pretrained(model_name)
    model_obj.eval().to(device)
    print(f"[{model_key}] Model loaded.")

    # Filter to patching categories and model-appropriate words
    if model_key == "mbert":
        word_list = [w for w in words
                     if w["category"] in PATCH_CATEGORIES and w["mbert_ok"] == "1"]
    else:
        # XLM-R and Llama-3 handle all languages
        word_list = [w for w in words if w["category"] in PATCH_CATEGORIES]

    n_unt  = sum(1 for w in word_list if w["category"] == "untranslatable")
    n_ctrl = sum(1 for w in word_list if w["category"] == "control")
    print(f"[{model_key}] {len(word_list)} words to patch: "
          f"{n_unt} untranslatable + {n_ctrl} control")
    print(f"[{model_key}] {len(word_list)} words × {num_layers} layers "
          f"= {len(word_list) * num_layers} patch runs")

    rows  = []
    total = len(word_list)

    for idx, word_row in enumerate(word_list):
        word     = word_row["word"]
        lang     = word_row["lang"]
        anchor   = word_row["anchor"]
        category = word_row["category"]
        key      = (word, lang)

        if key not in sentences:
            print(f"  WARNING: no sentences for ({word}, {lang}), skipping")
            continue
        if anchor not in anchor_sentences:
            print(f"  WARNING: no anchor sentence for '{anchor}', skipping ({word})")
            continue

        # Baseline d_en at final layer (1-indexed in CSV)
        baseline_key = (word, lang, num_layers)
        if baseline_key not in d_en_lookup:
            print(f"  WARNING: no baseline d_en for {baseline_key}, skipping")
            continue

        baseline_d_en = d_en_lookup[baseline_key]

        # Use sent_idx=0 for patching (see docstring above)
        native_sentence = sentences[key][0]
        anchor_sentence = anchor_sentences[anchor]

        # Capture anchor hidden states at all layers
        anchor_states = capture_anchor_states(
            model_obj, tokenizer, anchor_sentence, anchor, device, num_layers
        )

        # Compute anchor final-layer embedding for patched_d_en calculation
        anchor_final_emb = anchor_states[num_layers - 1].mean(axis=0)  # (hidden_dim,)

        # Patch at each layer
        for l in range(num_layers):
            patched_emb = patch_and_run(
                model_obj, tokenizer, model_key,
                native_sentence, word,
                anchor_states, patch_layer=l,
                device=device, num_layers=num_layers,
            )
            if patched_emb is None:
                print(f"  WARNING: '{word}' not found in tokenized sentence at L{l+1}; skipping word.")
                break  # skip all layers for this word

            patched_d_en = cosine_distance(patched_emb, anchor_final_emb)
            patch_effect = baseline_d_en - patched_d_en

            rows.append({
                "word":          word,
                "lang":          lang,
                "anchor":        anchor,
                "category":      category,
                "layer":         l + 1,   # 1-indexed to match d_en CSV
                "baseline_d_en": round(baseline_d_en, 6),
                "patched_d_en":  round(patched_d_en,  6),
                "patch_effect":  round(patch_effect,  6),
            })

        if (idx + 1) % 5 == 0 or (idx + 1) == total:
            print(f"  [{model_key}] {idx + 1}/{total} words done")

    return rows


# ── Output ────────────────────────────────────────────────────────────────────

def save_results(model_key: str, rows: list[dict]):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    path = os.path.join(RESULTS_DIR, f"patch_effects_{safe}.csv")
    if not rows:
        print(f"[{model_key}] No rows to save.")
        return
    fieldnames = ["word", "lang", "anchor", "category", "layer",
                  "baseline_d_en", "patched_d_en", "patch_effect"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[{model_key}] Saved {len(rows)} rows to {path}")


def save_plot(model_key: str, rows: list[dict]):
    """
    Two-panel figure:
      Top:    mean patch_effect by layer for untranslatable vs. control (line plot)
      Bottom: heatmap — language × layer, color = mean patch_effect (RdBu_r, 0-centered)
    """
    if not rows:
        return

    import seaborn as sns

    safe       = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    num_layers = MODEL_CONFIGS[model_key]["num_layers"]
    layers     = list(range(1, num_layers + 1))

    # ── Organise data ──────────────────────────────────────────────────────────
    # patch_by_cat[category][layer] → list of patch_effect values
    patch_by_cat = defaultdict(lambda: defaultdict(list))
    # patch_by_lang[lang][layer] → list of patch_effect values (untranslatable only)
    patch_by_lang = defaultdict(lambda: defaultdict(list))

    for row in rows:
        cat   = row["category"]
        layer = row["layer"]
        pe    = row["patch_effect"]
        patch_by_cat[cat][layer].append(pe)
        if cat == "untranslatable":
            patch_by_lang[row["lang"]][layer].append(pe)

    def layer_means(cat_dict):
        return np.array([np.mean(cat_dict[l]) if cat_dict[l] else np.nan
                         for l in layers])

    def layer_stds(cat_dict):
        return np.array([np.std(cat_dict[l]) / max(len(cat_dict[l]) ** 0.5, 1)
                         for l in layers])

    unt_means  = layer_means(patch_by_cat["untranslatable"])
    ctrl_means = layer_means(patch_by_cat["control"])
    unt_stds   = layer_stds(patch_by_cat["untranslatable"])
    ctrl_stds  = layer_stds(patch_by_cat["control"])

    # Language heatmap: rows = languages sorted by total |patch_effect|
    all_langs = sorted(patch_by_lang.keys(),
                       key=lambda lg: -sum(abs(v)
                                           for vals in patch_by_lang[lg].values()
                                           for v in vals))
    heatmap_data = np.array([
        [np.mean(patch_by_lang[lg][l]) if patch_by_lang[lg][l] else np.nan
         for l in layers]
        for lg in all_langs
    ])

    # ── Plot ───────────────────────────────────────────────────────────────────
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(12, 8),
                                          gridspec_kw={"height_ratios": [1, 1.4]})
    fig.suptitle(f"Activation Patching — {safe}", fontsize=13)

    # Top: line plot
    ax_top.axhline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.5)
    ax_top.plot(layers, unt_means,  color="crimson",    linewidth=2,
                label="untranslatable")
    ax_top.fill_between(layers, unt_means - unt_stds, unt_means + unt_stds,
                         color="crimson", alpha=0.15)
    ax_top.plot(layers, ctrl_means, color="forestgreen", linewidth=2,
                label="control")
    ax_top.fill_between(layers, ctrl_means - ctrl_stds, ctrl_means + ctrl_stds,
                         color="forestgreen", alpha=0.15)
    ax_top.set_xlabel("Layer")
    ax_top.set_ylabel("Mean patch effect\n(baseline − patched d_en)")
    ax_top.set_title("Mean patch effect by layer: untranslatables vs. controls")
    ax_top.legend(frameon=False)
    ax_top.set_xticks(layers)

    # Bottom: heatmap
    vmax = np.nanmax(np.abs(heatmap_data)) if not np.all(np.isnan(heatmap_data)) else 0.1
    sns.heatmap(
        heatmap_data,
        ax=ax_bot,
        xticklabels=[str(l) for l in layers],
        yticklabels=all_langs,
        cmap="RdBu_r",
        center=0,
        vmin=-vmax, vmax=vmax,
        linewidths=0.3,
        cbar_kws={"label": "patch effect"},
    )
    ax_bot.set_xlabel("Layer")
    ax_bot.set_ylabel("Language")
    ax_bot.set_title("Patch effect by language × layer (untranslatables; sorted by magnitude)")

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, f"patch_{safe}.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[{model_key}] Saved plot to {out_path}")


# ── Summary printout ──────────────────────────────────────────────────────────

def print_summary(model_key: str, rows: list[dict], target_layer: int):
    if not rows:
        return

    num_layers = MODEL_CONFIGS[model_key]["num_layers"]
    safe       = MODEL_SAFE_NAMES[model_key].replace("/", "_")

    print(f"\n{'=' * 65}")
    print(f"MODEL: {safe}")
    print(f"{'=' * 65}")

    for cat in ("untranslatable", "control"):
        cat_rows = [r for r in rows if r["category"] == cat]
        if not cat_rows:
            continue
        layer_rows = [r for r in cat_rows if r["layer"] == target_layer]
        if not layer_rows:
            continue
        effects = [r["patch_effect"] for r in layer_rows]
        langs   = set(r["lang"] for r in layer_rows)

        # Find peak layer
        by_layer = defaultdict(list)
        for r in cat_rows:
            by_layer[r["layer"]].append(r["patch_effect"])
        peak_layer = max(by_layer, key=lambda l: np.mean(by_layer[l]))
        peak_mean  = np.mean(by_layer[peak_layer])

        direction = "positive = English routing confirmed" if np.mean(effects) > 0 else "negative"
        print(f"\n  Category: {cat}")
        print(f"    mean patch_effect at L{target_layer} = {np.mean(effects):+.4f}  ({direction})")
        print(f"    n={len(set((r['word'], r['lang']) for r in layer_rows))} words, "
              f"{len(langs)} languages")
        print(f"    peak layer: L{peak_layer} (mean_effect = {peak_mean:+.4f})")

    # Difference at target layer
    unt_at   = [r["patch_effect"] for r in rows
                if r["category"] == "untranslatable" and r["layer"] == target_layer]
    ctrl_at  = [r["patch_effect"] for r in rows
                if r["category"] == "control"         and r["layer"] == target_layer]
    if unt_at and ctrl_at:
        diff = np.mean(unt_at) - np.mean(ctrl_at)
        sign = "Untranslatables show stronger English routing than controls." \
               if diff > 0 else "Controls show stronger or equal routing."
        print(f"\n  Difference (unt − ctrl) at L{target_layer} = {diff:+.4f}")
        print(f"  → {sign}")

    # Per-language-family breakdown (untranslatables only, target layer)
    unt_layer = [r for r in rows
                 if r["category"] == "untranslatable" and r["layer"] == target_layer]
    family_effects = defaultdict(list)
    for r in unt_layer:
        fam = LANG_TO_FAMILY.get(r["lang"], "Other")
        family_effects[fam].append(r["patch_effect"])
    if family_effects:
        print(f"\n  By language family (untranslatables, L{target_layer}):")
        for fam in sorted(family_effects, key=lambda f: -np.mean(family_effects[f])):
            vals = family_effects[fam]
            print(f"    {fam:12s}: mean = {np.mean(vals):+.4f}  n={len(vals)}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Activation patching for RQ2: does the model route "
                    "untranslatables through English representations?"
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Load data and print counts; do not load model.")
    parser.add_argument("--model", choices=["mbert", "xlmr", "llama3", "aya", "both", "all"],
                        default="both",
                        help="Which model(s) to run. 'both'=mbert+xlmr, 'all'=all four. (default: both)")
    parser.add_argument("--layer", type=int, default=6,
                        help="Layer to highlight in summary printout, 1-indexed (default: 6).")
    args = parser.parse_args()

    # Load data
    words_path   = os.path.join(DATA_DIR, "words.csv")
    sents_path   = os.path.join(DATA_DIR, "sentences.csv")
    anchors_path = os.path.join(DATA_DIR, "anchor_sentences.csv")

    for p in [words_path, sents_path, anchors_path]:
        if not os.path.exists(p):
            print(f"ERROR: {p} not found. Run src/build_dataset.py first.")
            sys.exit(1)

    words            = load_words(words_path)
    sentences        = load_sentences(sents_path)
    anchor_sentences = load_anchor_sentences(anchors_path)

    from collections import Counter
    patch_words = [w for w in words if w["category"] in PATCH_CATEGORIES]
    cats  = Counter(w["category"] for w in patch_words)
    langs = Counter(w["lang"] for w in patch_words)
    print(f"Loaded {len(words)} total words; {len(patch_words)} in patch categories")
    print(f"  Categories: {dict(cats)}")
    print(f"  Languages:  {dict(langs)}")

    if args.dry_run:
        print("\n--dry-run: stopping before model load.")
        return

    models_to_run = (["mbert", "xlmr"] if args.model == "both" else
                     ["mbert", "xlmr", "llama3", "aya"] if args.model == "all" else
                     [args.model])

    for model_key in models_to_run:
        d_en_lookup = load_d_en_csv(model_key)
        rows = run_patching(model_key, words, sentences, anchor_sentences, d_en_lookup)
        save_results(model_key, rows)
        save_plot(model_key, rows)
        print_summary(model_key, rows, args.layer)

    print("\nPatching complete.")


if __name__ == "__main__":
    main()
