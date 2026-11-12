"""
XL-WiC evaluation: cross-lingual word sense disambiguation.

For each language in XL-WiC that overlaps with our dataset (da, de, fr,
it, ja, ko, nl), we run mBERT on the word-in-context test set and measure
per-language accuracy. We then correlate per-language accuracy with per-
language Δ_L to test whether semantic flattening predicts worse word sense
discrimination.

Prediction: languages where mBERT shows more cultural flattening (more
negative Δ_L) should show worse cross-lingual word sense disambiguation,
because flattened representations lose the semantic precision needed to
distinguish word senses.

Task: given two sentences containing a target word, predict whether the
word has the same sense in both (binary: T/F).
Method: cosine similarity between target word representations. Threshold
at 0.5 (similarity > 0.5 → same sense). Also report ROC-AUC.

Data: data/xlwic_datasets/ (extracted from xlwic_datasets.zip)
Models: bert-base-multilingual-cased (CPU, feasible on login node)

Usage:
    python src/xlwic_eval.py [--max-per-lang 1000]
"""

import argparse
import csv
import os
import glob
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR    = "data"
RESULTS_DIR = "results"
XLWIC_ROOT  = os.path.join(DATA_DIR, "xlwic_datasets")
MBERT_NAME  = "bert-base-multilingual-cased"

# Languages in XL-WiC that overlap with our dataset
# Map XL-WiC language folder names to ISO 639-1 codes
LANG_MAP = {
    "danish_da":   "da",
    "german_de":   "de",
    "french_fr":   "fr",
    "italian_it":  "it",
    "japanese_ja": "ja",
    "korean_ko":   "ko",
    "dutch_nl":    "nl",
}


def find_xlwic_files(lang_folder):
    """Find test data and gold files for a language."""
    lang_code = lang_folder.split("_")[-1]  # e.g. "da" from "danish_da"
    for subdir in ["xlwic_wn", "xlwic_wikt"]:
        folder = os.path.join(XLWIC_ROOT, subdir, lang_folder)
        data_path = os.path.join(folder, f"{lang_code}_test_data.txt")
        gold_path = os.path.join(folder, f"{lang_code}_test_gold.txt")
        if os.path.exists(data_path) and os.path.exists(gold_path):
            return data_path, gold_path
    return None, None


def load_xlwic(data_path, gold_path, max_examples):
    """
    Load XL-WiC examples.
    Data format: word, POS, start1, end1, start2, end2, sent1, sent2
    Gold: 1 (same sense) or 0 (different sense)
    """
    examples = []
    with open(data_path, encoding="utf-8") as fd, \
         open(gold_path, encoding="utf-8") as fg:
        for data_line, gold_line in zip(fd, fg):
            parts = data_line.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue
            word  = parts[0]
            start1, end1 = int(parts[2]), int(parts[3])
            start2, end2 = int(parts[4]), int(parts[5])
            sent1, sent2  = parts[6], parts[7]
            label = int(gold_line.strip())
            examples.append({
                "word": word,
                "sent1": sent1, "start1": start1, "end1": end1,
                "sent2": sent2, "start2": start2, "end2": end2,
                "label": label,
            })
            if len(examples) >= max_examples:
                break
    return examples


def get_word_embedding(model, tokenizer, sentence, char_start, char_end, device):
    """
    Get mBERT embedding for the word at [char_start:char_end] in sentence.
    Returns (hidden_dim,) numpy array from the last hidden layer.
    """
    import torch

    # Tokenize with character-to-token mapping
    enc = tokenizer(sentence, return_tensors="pt",
                    truncation=True, max_length=256,
                    return_offsets_mapping=True)
    offsets = enc["offset_mapping"][0].tolist()

    # Find token indices that overlap with the target span
    tgt_indices = []
    for i, (tok_start, tok_end) in enumerate(offsets):
        if tok_start == tok_end:  # special tokens
            continue
        if tok_end > char_start and tok_start < char_end:
            tgt_indices.append(i)

    if not tgt_indices:
        tgt_indices = list(range(1, len(offsets) - 1))

    enc_no_offset = {k: v.to(device) for k, v in enc.items()
                     if k != "offset_mapping"}
    with torch.no_grad():
        out = model(**enc_no_offset, output_hidden_states=True)

    last_hidden = out.hidden_states[-1][0]  # (seq_len, hidden)
    emb = last_hidden[tgt_indices].mean(dim=0).cpu().float().numpy()
    return emb


def cosine_sim(a, b):
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(np.dot(a, b))


def load_per_lang_delta(target_layer=26):
    """Load per-language Δ_L for Llama-3 at target layer."""
    path = os.path.join(RESULTS_DIR, "d_en_meta-llama_Meta-Llama-3-8B.csv")
    words_meta = {}
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["category"] in ("untranslatable", "control"):
                words_meta[(r["word"], r["lang"])] = r["category"]

    by_lang = defaultdict(lambda: defaultdict(list))
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) == target_layer:
                cat = words_meta.get((r["word"], r["lang"]))
                if cat:
                    by_lang[r["lang"]][cat].append(float(r["d_en"]))

    deltas = {}
    for lang, cats in by_lang.items():
        u = cats.get("untranslatable", [])
        c = cats.get("control", [])
        if len(u) >= 2 and len(c) >= 2:
            deltas[lang] = np.mean(u) - np.mean(c)
    return deltas


def run(max_per_lang):
    import torch
    from transformers import AutoTokenizer, AutoModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading mBERT ({MBERT_NAME}) on CPU ...")
    tokenizer = AutoTokenizer.from_pretrained(MBERT_NAME, local_files_only=True)
    model     = AutoModel.from_pretrained(MBERT_NAME, local_files_only=True)
    model.eval().to(device)
    print("Model loaded.")

    per_lang_delta = load_per_lang_delta(target_layer=26)

    lang_results = {}
    for lang_folder, lang_code in LANG_MAP.items():
        data_path, gold_path = find_xlwic_files(lang_folder)
        if not data_path:
            print(f"  [{lang_code}] not found, skipping")
            continue

        print(f"\n[{lang_code}] Loading up to {max_per_lang} examples ...")
        examples = load_xlwic(data_path, gold_path, max_per_lang)
        print(f"  Loaded {len(examples)} examples")

        sims = []
        labels = []
        for ex in examples:
            e1 = get_word_embedding(model, tokenizer,
                                    ex["sent1"], ex["start1"], ex["end1"], device)
            e2 = get_word_embedding(model, tokenizer,
                                    ex["sent2"], ex["start2"], ex["end2"], device)
            sims.append(cosine_sim(e1, e2))
            labels.append(ex["label"])

        sims   = np.array(sims)
        labels = np.array(labels)

        # Threshold at 0.5
        preds = (sims > 0.5).astype(int)
        acc   = float((preds == labels).mean())

        # ROC-AUC
        from sklearn.metrics import roc_auc_score
        try:
            auc = roc_auc_score(labels, sims)
        except Exception:
            auc = float("nan")

        delta = per_lang_delta.get(lang_code, float("nan"))

        delta_str = f"{delta:+.4f}" if not np.isnan(delta) else "n/a"
        print(f"  {lang_code}: acc={acc:.4f}  AUC={auc:.4f}  Δ_L(L26)={delta_str}")
        lang_results[lang_code] = {"acc": acc, "auc": auc, "delta": delta,
                                   "n": len(examples)}

    # Correlation
    from scipy import stats as sc
    langs = [l for l, v in lang_results.items()
             if not np.isnan(v["delta"]) and not np.isnan(v["auc"])]
    if len(langs) >= 4:
        deltas = [lang_results[l]["delta"] for l in langs]
        accs   = [lang_results[l]["acc"]   for l in langs]
        aucs   = [lang_results[l]["auc"]   for l in langs]

        r_acc, p_acc = sc.spearmanr(deltas, accs)
        r_auc, p_auc = sc.spearmanr(deltas, aucs)

        print(f"\n{'='*60}")
        print(f"XL-WiC correlation with Llama-3 Δ_L at L26 (n={len(langs)}):")
        print(f"  Spearman ρ(Δ_L, accuracy) = {r_acc:+.3f}  p={p_acc:.4f}")
        print(f"  Spearman ρ(Δ_L, AUC)      = {r_auc:+.3f}  p={p_auc:.4f}")
        if p_acc < 0.10 or p_auc < 0.10:
            if r_acc > 0 or r_auc > 0:
                print("  → More flattening (negative Δ) → lower WSD accuracy.")
                print("    Consistent with: cultural semantic flattening degrades sense discrimination.")
            else:
                print("  → Unexpected direction.")
        else:
            print("  → No significant correlation (p≥0.10).")

        # Save
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(os.path.join(RESULTS_DIR, "xlwic_eval.csv"), "w",
                  newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["lang", "n", "acc", "auc", "delta_L26"])
            w.writeheader()
            for l in sorted(langs):
                w.writerow({"lang": l, "n": lang_results[l]["n"],
                            "acc": round(lang_results[l]["acc"], 4),
                            "auc": round(lang_results[l]["auc"], 4),
                            "delta_L26": round(lang_results[l]["delta"], 6)})
        print(f"Saved results/xlwic_eval.csv")

        # Plot
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.scatter(deltas, accs, color="crimson", s=80, zorder=3)
        for l, d, a in zip(langs, deltas, accs):
            ax.annotate(l, (d, a), textcoords="offset points",
                        xytext=(4, 3), fontsize=9)
        if len(langs) >= 3:
            m, b = np.polyfit(deltas, accs, 1)
            xr = np.linspace(min(deltas), max(deltas), 50)
            ax.plot(xr, m*xr+b, "k--", linewidth=1, alpha=0.6)
        ax.set_xlabel("Llama-3 Δ_L at L26 (more negative = more flattening)")
        ax.set_ylabel("mBERT XL-WiC accuracy")
        ax.set_title(f"Does flattening predict worse sense discrimination?\n"
                     f"ρ={r_acc:+.3f}  p={p_acc:.3f}  n={len(langs)}")
        ax.axvline(0, color="gray", linewidth=0.5, linestyle=":")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "xlwic_eval.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Plot saved to results/xlwic_eval.png")
    else:
        print(f"Too few languages with both Δ_L and XL-WiC ({len(langs)}).")

    print("\nXL-WiC evaluation complete.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-lang", type=int, default=1000)
    args = parser.parse_args()
    run(args.max_per_lang)


if __name__ == "__main__":
    main()
