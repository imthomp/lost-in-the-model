"""
Direct comparison with Havaldar et al. (2023) "Multilingual Language Models
Are Not Multicultural."

Havaldar et al. define Distance-Based Similarity (DBS): the Pearson
correlation between pairwise within-language distance matrices for a set
of words in (a) the source language and (b) English.  High DBS means the
model's representation of those words in the source language mirrors the
English geometric structure — i.e., the model imposes English geometry on
the non-English words.

We apply DBS to our word sets and show:

  Part A — DBS metric on our words
    For each language × category group (≥4 words):
      D_native  = pairwise cosine distances in native-language embeddings
      D_anchor  = pairwise cosine distances in English anchor embeddings
      DBS       = Pearson(upper_tri(D_native), upper_tri(D_anchor))
    Compare: controls vs. untranslatables.
    Prediction: controls have HIGHER DBS (native structure mirrors English),
                untranslatables have LOWER DBS (no English structural analogue).

  Part B — d_en profile comparison
    Our controls serve as a proxy for Havaldar's 271 translatable NRC emotion
    words: they are matched translatable words in the same semantic domains.
    Show their d_en distribution vs. untranslatables — this frames our Δ_L
    as an extension of Havaldar that additionally separates by word type.

Uses:
  results/embeddings_bert-base-multilingual-cased.npz  (native word embeddings)
  results/d_en_bert-base-multilingual-cased.csv        (d_en values at each layer)
  data/words.csv, data/anchor_sentences.csv
  bert-base-multilingual-cased loaded on CPU to embed English anchors

Outputs:
  results/havaldar_compare.csv   — per (lang, category): DBS, n_words, mean_d_en
  results/havaldar_compare.png   — two-panel: DBS by category, d_en distributions
"""

import csv
import os
from collections import defaultdict
from itertools import combinations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR    = "data"
RESULTS_DIR = "results"

MBERT_NAME  = "bert-base-multilingual-cased"
MBERT_SAFE  = "bert-base-multilingual-cased"
TARGET_LAYER = 6   # 1-indexed; layer 6 is peak for mBERT


def cosine_distance(a, b):
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(1.0 - np.dot(a, b))


def upper_tri_values(matrix):
    """Return flattened upper-triangle values (excluding diagonal)."""
    n = matrix.shape[0]
    idx = np.triu_indices(n, k=1)
    return matrix[idx]


def pairwise_distance_matrix(embeddings):
    """
    embeddings: list of 1-D np.ndarray, length n
    Returns n×n cosine distance matrix.
    """
    n = len(embeddings)
    mat = np.zeros((n, n))
    for i, j in combinations(range(n), 2):
        d = cosine_distance(embeddings[i], embeddings[j])
        mat[i, j] = d
        mat[j, i] = d
    return mat


def load_native_embeddings(npz_path, layer_idx):
    """
    Returns {(word, lang): embedding_vector} at given 0-indexed layer.
    """
    npz = np.load(npz_path)
    out = {}
    for key in npz.keys():
        if "__" not in key:
            continue
        parts = key.split("__", 1)
        word, lang = parts[0], parts[1]
        arr = npz[key]          # (num_layers, hidden_dim)
        out[(word, lang)] = arr[layer_idx]
    return out


def load_d_en(path, layer):
    """Returns {(word, lang): d_en} at given 1-indexed layer."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) == layer:
                out[(r["word"], r["lang"])] = float(r["d_en"])
    return out


def load_words():
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        return [r for r in csv.DictReader(f)
                if r["category"] in ("untranslatable", "control")]


def load_anchor_sentences():
    with open(os.path.join(DATA_DIR, "anchor_sentences.csv"), encoding="utf-8") as f:
        return {r["anchor"]: r["sentence"] for r in csv.DictReader(f)}


def embed_anchors(anchor_sents, tokenizer, model, device):
    """
    Returns {anchor_word: embedding_vector} using mBERT at TARGET_LAYER.
    Runs on CPU; takes ~2-5 min for ~100 anchors.
    """
    import torch

    out = {}
    for anchor, sentence in anchor_sents.items():
        inputs = tokenizer(sentence, return_tensors="pt",
                           truncation=True, max_length=128).to(device)
        with torch.no_grad():
            hidden = model(**inputs, output_hidden_states=True).hidden_states
        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        anchor_lower = anchor.split()[0].lower()
        indices = [i for i, t in enumerate(tokens)
                   if anchor_lower in t.lower().replace("##", "").replace("▁", "")]
        if not indices:
            indices = list(range(1, len(tokens) - 1))
        emb = hidden[TARGET_LAYER][0, indices, :].cpu().float().numpy().mean(axis=0)
        out[anchor] = emb

    return out


def compute_dbs(native_embs, anchor_embs):
    """
    native_embs: list of native-language embedding vectors
    anchor_embs: list of English anchor embedding vectors (same order)
    Returns Pearson r between upper-triangular pairwise distance matrices.
    Returns None if < 2 words.
    """
    from scipy import stats as scipy_stats

    n = len(native_embs)
    if n < 3:
        return None

    D_native = pairwise_distance_matrix(native_embs)
    D_anchor = pairwise_distance_matrix(anchor_embs)

    tri_n = upper_tri_values(D_native)
    tri_a = upper_tri_values(D_anchor)

    if tri_n.std() < 1e-8 or tri_a.std() < 1e-8:
        return None

    r, _ = scipy_stats.pearsonr(tri_n, tri_a)
    return float(r)


def run():
    from scipy import stats as scipy_stats
    import torch
    from transformers import AutoTokenizer, AutoModel

    words       = load_words()
    anchor_sents = load_anchor_sentences()
    word_meta    = {(r["word"], r["lang"]): r for r in words}

    npz_path = os.path.join(RESULTS_DIR, f"embeddings_{MBERT_SAFE}.npz")
    den_path = os.path.join(RESULTS_DIR, f"d_en_{MBERT_SAFE}.csv")

    print(f"Loading native embeddings from {npz_path} ...")
    native_embs = load_native_embeddings(npz_path, layer_idx=TARGET_LAYER - 1)
    d_en_map    = load_d_en(den_path, layer=TARGET_LAYER)

    print(f"Loaded {len(native_embs)} native embeddings, {len(d_en_map)} d_en values")

    # Embed English anchors on CPU
    print(f"\nLoading mBERT for anchor embedding (CPU) ...")
    device    = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(MBERT_NAME)
    model_obj = AutoModel.from_pretrained(MBERT_NAME)
    model_obj.eval().to(device)

    print(f"Embedding {len(anchor_sents)} English anchor sentences ...")
    anchor_emb_map = embed_anchors(anchor_sents, tokenizer, model_obj, device)
    print(f"  Done. Embedded {len(anchor_emb_map)} anchors.")

    del model_obj
    import gc; gc.collect()

    # Group words by (lang, category)
    by_lang_cat = defaultdict(list)
    for w in words:
        key = (w["word"], w["lang"])
        if key not in native_embs or key not in d_en_map:
            continue
        anchor = w["anchor"]
        if anchor not in anchor_emb_map:
            continue
        by_lang_cat[(w["lang"], w["category"])].append({
            "word":       w["word"],
            "native_emb": native_embs[key],
            "anchor_emb": anchor_emb_map[anchor],
            "d_en":       d_en_map[key],
        })

    # Compute DBS per (lang, category)
    rows = []
    for (lang, category), items in sorted(by_lang_cat.items()):
        if len(items) < 3:
            continue
        nat  = [it["native_emb"] for it in items]
        anc  = [it["anchor_emb"] for it in items]
        dens = [it["d_en"]       for it in items]

        dbs = compute_dbs(nat, anc)
        rows.append({
            "lang":     lang,
            "category": category,
            "n_words":  len(items),
            "dbs":      round(dbs, 4) if dbs is not None else "",
            "mean_d_en":round(float(np.mean(dens)), 4),
        })

    if not rows:
        print("No groups with ≥3 words found.")
        return

    # Summary stats
    print(f"\n{'='*60}")
    print(f"DBS comparison (mBERT L{TARGET_LAYER}):")
    by_cat = defaultdict(list)
    for r in rows:
        if r["dbs"] != "":
            by_cat[r["category"]].append(float(r["dbs"]))

    u_dbs = by_cat.get("untranslatable", [])
    c_dbs = by_cat.get("control", [])

    for cat, vals in [("untranslatable", u_dbs), ("control", c_dbs)]:
        if vals:
            print(f"  {cat} (n_groups={len(vals)}): "
                  f"mean DBS={np.mean(vals):.3f}  median={np.median(vals):.3f}")

    if u_dbs and c_dbs:
        t, p = scipy_stats.ttest_ind(u_dbs, c_dbs)
        d = (np.mean(c_dbs) - np.mean(u_dbs)) / (np.std(u_dbs + c_dbs, ddof=1) + 1e-10)
        print(f"\n  controls vs. untranslatables:")
        print(f"  DBS:  ctrl={np.mean(c_dbs):.3f}  untr={np.mean(u_dbs):.3f}  "
              f"t={t:.3f}  p={p:.4f}  Cohen's d={d:.3f}")
        if np.mean(c_dbs) > np.mean(u_dbs) and p < 0.10:
            print("  → Controls have HIGHER DBS: native structure mirrors English more.")
            print("    Consistent with Havaldar et al. (2023): translatable words mirror English.")
            print("    Untranslatables have LOWER DBS: their native structure is genuinely distinct.")
        elif np.mean(u_dbs) > np.mean(c_dbs):
            print("  → Untranslatables show HIGHER DBS: their native structure mirrors English more.")
            print("    Both Δ_L and DBS agree: untranslatables are more English-anchored.")
        else:
            print("  → No significant difference (p≥0.10).")

    # d_en summary
    print(f"\n  d_en at L{TARGET_LAYER} (lower = closer to English anchor):")
    den_by_cat = {}
    for cat, crows in [("untranslatable", [r for r in rows if r["category"]=="untranslatable"]),
                       ("control",        [r for r in rows if r["category"]=="control"])]:
        if crows:
            dens = [r["mean_d_en"] for r in crows]
            den_by_cat[cat] = np.mean(dens)
            print(f"  {cat}: mean d_en={np.mean(dens):.4f}")
    if "untranslatable" in den_by_cat and "control" in den_by_cat:
        if den_by_cat["untranslatable"] < den_by_cat["control"]:
            print("  → Untranslatables CLOSER to English anchors (Δ_L < 0 confirmed by d_en).")

    # Per-language table
    print(f"\n  {'lang':5s} {'cat':15s} {'n':4s} {'DBS':7s} {'mean_d_en':10s}")
    for r in sorted(rows, key=lambda x: (x["category"], x["lang"])):
        dbs_str = f"{float(r['dbs']):+.3f}" if r["dbs"] != "" else "  n/a"
        print(f"  {r['lang']:5s} {r['category']:15s} {r['n_words']:4d} "
              f"{dbs_str:7s} {r['mean_d_en']:10.4f}")

    save_csv(rows)
    save_plot(rows, u_dbs, c_dbs)
    print("\nHavaldar comparison complete.")


def save_csv(rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "havaldar_compare.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["lang", "category", "n_words", "dbs", "mean_d_en"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {path}")


def save_plot(rows, u_dbs, c_dbs):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = {"untranslatable": "crimson", "control": "steelblue"}

    # Panel 1: DBS distributions
    for cat, vals in [("control", c_dbs), ("untranslatable", u_dbs)]:
        if vals:
            ax1.hist(vals, bins=12, alpha=0.65, color=colors[cat],
                     label=f"{cat} (μ={np.mean(vals):.3f}, n={len(vals)})",
                     density=True)
    ax1.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax1.set_xlabel("Distance-Based Similarity (DBS)")
    ax1.set_ylabel("Density")
    ax1.set_title(f"DBS: native structure mirrors English?\n"
                  f"(Havaldar metric applied to our word sets, mBERT L{TARGET_LAYER})")
    ax1.legend(fontsize=8)

    # Panel 2: mean d_en by category and lang, scatter
    for cat in ("untranslatable", "control"):
        cat_rows = [r for r in rows if r["category"] == cat and r["dbs"] != ""]
        if not cat_rows:
            continue
        xs = [float(r["dbs"])      for r in cat_rows]
        ys = [float(r["mean_d_en"]) for r in cat_rows]
        ax2.scatter(xs, ys, color=colors[cat], alpha=0.7, s=50,
                    label=cat, zorder=3)
        for r in cat_rows:
            if r["dbs"] != "":
                ax2.annotate(r["lang"], (float(r["dbs"]), r["mean_d_en"]),
                             textcoords="offset points", xytext=(3, 2), fontsize=7)

    ax2.set_xlabel("DBS (structural similarity to English)")
    ax2.set_ylabel(f"Mean d_en at L{TARGET_LAYER}")
    ax2.set_title("DBS vs. Δ_L proxy: two metrics, same phenomenon?\n"
                  "(controls should cluster lower-right: high DBS, low d_en)")
    ax2.legend(fontsize=8)
    ax2.axhline(0, color="gray", linewidth=0.5, linestyle=":")
    ax2.axvline(0, color="gray", linewidth=0.5, linestyle=":")

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "havaldar_compare.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)


if __name__ == "__main__":
    run()
