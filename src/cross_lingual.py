"""
Cross-lingual distance analysis for untranslatable words.

Two analyses:

  A. Cross-lingual d between untranslatables across language pairs
     Tests Coulson Rich's question: "does saudade exist in German?"
     For semantically related untranslatables from different languages,
     compare d(unt_i, unt_j) to d(unt_i, en_anchor_i).
     - If d(unt_i, unt_j) < d(unt_i, en_anchor) → words cluster together,
       non-English semantic structure preserved.
     - If d(unt_i, unt_j) > d(unt_i, en_anchor) → each word collapsed
       toward its own English anchor, English-centric flattening confirmed.

  B. Untranslatability index
     For each word, find its nearest English neighbor among the
     english_control embeddings (longing, sadness, joy, fear, ...).
     Controls should have a tight nearest English neighbor (exact translation);
     untranslatables should remain farther from any English word even at best.
     This is the empirical answer to "how do we know these words are
     actually untranslatable?"

Usage:
    python src/cross_lingual.py [--model mbert|xlmr|both] [--layer 6]
"""

import argparse
import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import combinations

DATA_DIR = "data"
RESULTS_DIR = "results"

MODEL_SAFE_NAMES = {
    "mbert":  "bert-base-multilingual-cased",
    "xlmr":   "xlm-roberta-large",
    "llama3": "meta-llama/Meta-Llama-3-8B",
}

# ── Semantic clusters of related untranslatables ──────────────────────────────
# Each cluster groups words that share a semantic neighbourhood even though
# they have distinct anchors (no single English equivalent exists for any of them).
SISTER_CLUSTERS = {
    "longing/melancholy": [
        ("saudade",       "pt"),
        ("Sehnsucht",     "de"),
        ("hiraeth",       "cy"),
        ("тоска",         "ru"),
        ("hüzün",         "tr"),
        ("Weltschmerz",   "de"),
    ],
    "coziness/warmth/community": [
        ("hygge",         "da"),
        ("gezelligheid",  "nl"),
        ("Gemüt",         "de"),
        ("friluftsliv",   "no"),
        ("talkoot",       "fi"),
        ("dugnad",        "no"),
    ],
    "joy/contentment": [
        ("keyif",         "tr"),
        ("voorpret",      "nl"),
        ("kalsarikännit", "fi"),
        ("hygge",         "da"),
    ],
    "shame/embarrassment": [
        ("vergüenza ajena", "es"),
        ("myötähäpeä",    "fi"),
        ("Schadenfreude", "de"),  # note: Schadenfreude is different but same shame family
    ],
}

# ── Same-anchor control groups for baseline comparison ───────────────────────
CONTROL_GROUPS = {
    "sadness": [
        ("tristeza",  "pt"),
        ("grусть",    "ru"),
        ("tristesse", "fr"),
        ("üzüntü",    "tr"),
        ("tristwch",  "cy"),
        ("sorg",      "no"),
        ("tristezza", "it"),
    ],
    "joy": [
        ("alegria",   "pt"),
        ("glæde",     "da"),
        ("Freude",    "de"),
        ("joie",      "fr"),
        ("alegría",   "es"),
        ("vreugde",   "nl"),
        ("gioia",     "it"),
        ("sevinç",    "tr"),
    ],
    "fear": [
        ("medo",      "pt"),
        ("frygt",     "da"),
        ("pelko",     "fi"),
        ("miedo",     "es"),
        ("frykt",     "no"),
        ("paura",     "it"),
        ("страх",     "ru"),
        ("korku",     "tr"),
        ("peur",      "fr"),
        ("ofn",       "cy"),
    ],
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(1.0 - np.dot(a, b))


def load_npz(model_key: str) -> dict:
    """Load embeddings NPZ → {(word, lang): (num_layers, hidden_dim)}."""
    safe = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    path = os.path.join(RESULTS_DIR, f"embeddings_{safe}.npz")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Run extract_embeddings.py first.")
        sys.exit(1)
    raw = np.load(path)
    out = {}
    for key in raw.files:
        # Key format: "word__lang"
        word, lang = key.split("__", 1)
        out[(word, lang)] = raw[key]
    return out


def load_d_en_csv(model_key: str) -> dict:
    """Load d_en CSV → {(word, lang, layer): d_en}."""
    safe = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    path = os.path.join(RESULTS_DIR, f"d_en_{safe}.csv")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found.")
        sys.exit(1)
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[(row["word"], row["lang"], int(row["layer"]))] = float(row["d_en"])
    return out


def load_words() -> list[dict]:
    path = os.path.join(DATA_DIR, "words.csv")
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pairwise_mean_d(embs: dict, group: list[tuple], layer: int) -> list[float]:
    """Return all pairwise cosine distances for a group at a given layer."""
    vecs = []
    for word, lang in group:
        if (word, lang) in embs:
            vecs.append(embs[(word, lang)][layer - 1])
        else:
            # Try case-insensitive fallback
            match = next(
                (k for k in embs if k[0].lower() == word.lower() and k[1] == lang),
                None
            )
            if match:
                vecs.append(embs[match][layer - 1])
    distances = [cosine_distance(vecs[i], vecs[j])
                 for i, j in combinations(range(len(vecs)), 2)]
    return distances


# ── Section A: Cross-lingual d ────────────────────────────────────────────────

def section_cross_lingual(embs: dict, d_en: dict, layer: int, model_key: str):
    print("\n" + "=" * 65)
    print(f"SECTION A: Cross-lingual d between untranslatables at L{layer}")
    print("  Tests: does saudade cluster with Sehnsucht and hiraeth,")
    print("  or does each word collapse toward its own English anchor?")
    print("  If d(word_i, word_j) > d(word_i, en_anchor): English-centric.")
    print("=" * 65)

    # ── A1: Sister cluster pairwise distances ─────────────────────────────
    print("\n  A1: Pairwise cross-lingual d within semantic clusters\n")
    print(f"  {'cluster':<30s}  {'n_pairs':>7s}  {'mean_d':>7s}  {'min_d':>7s}  {'max_d':>7s}")
    print("  " + "-" * 60)

    cluster_means = {}
    for cluster_name, group in SISTER_CLUSTERS.items():
        dists = pairwise_mean_d(embs, group, layer)
        if not dists:
            continue
        cluster_means[cluster_name] = np.mean(dists)
        print(f"  {cluster_name:<30s}  {len(dists):>7d}  "
              f"{np.mean(dists):>7.3f}  {min(dists):>7.3f}  {max(dists):>7.3f}")

    print(f"\n  A2: Same-anchor control pairwise distances (baseline)\n")
    print(f"  {'group':<30s}  {'n_pairs':>7s}  {'mean_d':>7s}  {'min_d':>7s}  {'max_d':>7s}")
    print("  " + "-" * 60)

    ctrl_means = {}
    for group_name, group in CONTROL_GROUPS.items():
        dists = pairwise_mean_d(embs, group, layer)
        if not dists:
            continue
        ctrl_means[group_name] = np.mean(dists)
        print(f"  {group_name:<30s}  {len(dists):>7d}  "
              f"{np.mean(dists):>7.3f}  {min(dists):>7.3f}  {max(dists):>7.3f}")

    if cluster_means and ctrl_means:
        unt_grand = np.mean(list(cluster_means.values()))
        ctrl_grand = np.mean(list(ctrl_means.values()))
        print(f"\n  Grand mean cross-lingual d:")
        print(f"    Untranslatable clusters: {unt_grand:.3f}")
        print(f"    Same-anchor controls:    {ctrl_grand:.3f}")
        if unt_grand < ctrl_grand:
            print("  → Untranslatables MORE tightly clustered than controls "
                  "(English-centric collapse: both unt_i and unt_j pulled toward "
                  "the same English region)")
        else:
            print("  → Untranslatables LESS tightly clustered than controls "
                  "(words maintain cross-lingual distinctiveness)")

    # ── A3: Sister-pair spotlight ─────────────────────────────────────────
    print(f"\n  A3: Spotlight — saudade, Sehnsucht, hiraeth at L{layer}")
    print(f"  Compares d(word_i, word_j) to each word's d_en\n")

    triplet = [("saudade", "pt"), ("Sehnsucht", "de"), ("hiraeth", "cy")]
    triplet_vecs = {}
    for word, lang in triplet:
        key = (word, lang)
        if key in embs:
            triplet_vecs[key] = embs[key][layer - 1]

    if len(triplet_vecs) == 3:
        keys = list(triplet_vecs.keys())
        print(f"  {'pair':<35s}  {'cross-lingual d':>15s}  {'d_en_i':>8s}  {'d_en_j':>8s}")
        print("  " + "-" * 70)
        for i, j in combinations(range(len(keys)), 2):
            ki, kj = keys[i], keys[j]
            d_cross = cosine_distance(triplet_vecs[ki], triplet_vecs[kj])
            d_i = d_en.get((ki[0], ki[1], layer), float("nan"))
            d_j = d_en.get((kj[0], kj[1], layer), float("nan"))
            pair_label = f"{ki[0]}({ki[1]}) ↔ {kj[0]}({kj[1]})"
            verdict = "unt closer to each other" if d_cross < min(d_i, d_j) else "unt closer to English"
            print(f"  {pair_label:<35s}  {d_cross:>15.3f}  {d_i:>8.3f}  {d_j:>8.3f}"
                  f"  [{verdict}]")

    # ── A4: Layer profile of cross-lingual d ─────────────────────────────
    words = load_words()
    all_unt = [(w["word"], w["lang"]) for w in words if w["category"] == "untranslatable"]
    all_ctrl_sadness = CONTROL_GROUPS["sadness"]

    num_layers = max(embs[k].shape[0] for k in embs)
    print(f"\n  A4: Cross-lingual d by layer (all untranslatable pairs vs. sadness controls)\n")
    print(f"  {'layer':>6s}  {'unt_cross_d':>12s}  {'ctrl_cross_d':>13s}  {'ratio':>6s}")
    print("  " + "-" * 42)
    for l in range(1, num_layers + 1):
        unt_dists  = pairwise_mean_d(embs, all_unt,          l)
        ctrl_dists = pairwise_mean_d(embs, all_ctrl_sadness, l)
        if not unt_dists or not ctrl_dists:
            continue
        mu_unt  = np.mean(unt_dists)
        mu_ctrl = np.mean(ctrl_dists)
        ratio   = mu_unt / mu_ctrl if mu_ctrl else float("nan")
        print(f"  L{l:02d}    {mu_unt:>12.3f}  {mu_ctrl:>13.3f}  {ratio:>6.2f}")

    # ── Save cross-lingual layer plot ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    unt_means, ctrl_means_layer = [], []
    layers_range = range(1, num_layers + 1)
    for l in layers_range:
        unt_dists  = pairwise_mean_d(embs, all_unt,          l)
        ctrl_dists = pairwise_mean_d(embs, all_ctrl_sadness, l)
        unt_means.append(np.mean(unt_dists)  if unt_dists  else np.nan)
        ctrl_means_layer.append(np.mean(ctrl_dists) if ctrl_dists else np.nan)

    ax.plot(list(layers_range), unt_means,        color="crimson",    linewidth=1.8,
            label="All untranslatable pairs")
    ax.plot(list(layers_range), ctrl_means_layer, color="forestgreen", linewidth=1.8,
            linestyle="--", label="Same-anchor controls (sadness)")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean pairwise cross-lingual cosine distance")
    ax.set_title(f"Cross-lingual distances by layer — {MODEL_SAFE_NAMES[model_key]}", fontsize=10)
    ax.legend(fontsize=9)
    ax.set_xticks(list(layers_range))
    fig.tight_layout()
    safe = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    out_path = os.path.join(RESULTS_DIR, f"cross_lingual_{safe}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Plot saved to {out_path}")


# ── Section B: Untranslatability index ───────────────────────────────────────

def section_untranslatability_index(embs: dict, layer: int, model_key: str):
    print("\n" + "=" * 65)
    print(f"SECTION B: Untranslatability index at L{layer}")
    print("  For each word: distance to nearest English-control embedding.")
    print("  English controls: longing, sadness, joy, fear, coziness,")
    print("  nostalgia, melancholy, resilience.")
    print("  Prediction: controls have a tight nearest neighbor (near 0);")
    print("  untranslatables remain farther even from their best English match.")
    print("=" * 65)

    words = load_words()

    # Collect english_control embeddings
    en_ctrl_words = [(w["word"], w["lang"]) for w in words
                     if w["category"] == "english_control"]
    en_ctrl_embs = {(w, l): embs[(w, l)][layer - 1]
                    for w, l in en_ctrl_words if (w, l) in embs}

    if not en_ctrl_embs:
        print("  ERROR: no english_control embeddings found in NPZ.")
        return

    # For each word, find nearest English neighbor
    results = []
    for wd in words:
        word, lang, cat = wd["word"], wd["lang"], wd["category"]
        if cat in ("english_control", "random_baseline"):
            continue
        key = (word, lang)
        if key not in embs:
            continue
        vec = embs[key][layer - 1]
        dists = {en_word: cosine_distance(vec, en_vec)
                 for (en_word, _), en_vec in en_ctrl_embs.items()}
        nearest_word = min(dists, key=dists.get)
        nearest_d    = dists[nearest_word]
        mean_d       = np.mean(list(dists.values()))
        results.append({
            "word":         word,
            "lang":         lang,
            "category":     cat,
            "nearest_en":   nearest_word,
            "nearest_d":    nearest_d,
            "mean_en_d":    mean_d,
        })

    # Summary by category
    print(f"\n  B1: Mean nearest-English-neighbor distance by category\n")
    print(f"  {'category':<20s}  {'n':>4s}  {'mean_nearest_d':>14s}  {'mean_mean_d':>11s}")
    print("  " + "-" * 55)
    for cat in ["untranslatable", "control", "cultural_noun"]:
        subset = [r for r in results if r["category"] == cat]
        if not subset:
            continue
        nn_dists   = [r["nearest_d"]  for r in subset]
        mean_dists = [r["mean_en_d"]  for r in subset]
        print(f"  {cat:<20s}  {len(subset):>4d}  "
              f"{np.mean(nn_dists):>14.3f}  {np.mean(mean_dists):>11.3f}")

    # Top-10 most-untranslatable (farthest from any English control)
    unt_results = sorted(
        [r for r in results if r["category"] == "untranslatable"],
        key=lambda x: x["nearest_d"], reverse=True
    )
    print(f"\n  B2: Most untranslatable words (farthest nearest-English-neighbor)\n")
    print(f"  {'word':<20s} {'lang':>4s}  {'nearest_en':<12s}  {'nearest_d':>9s}")
    print("  " + "-" * 52)
    for r in unt_results[:10]:
        print(f"  {r['word']:<20s} {r['lang']:>4s}  "
              f"{r['nearest_en']:<12s}  {r['nearest_d']:>9.3f}")

    # Bottom-10 (most flattened — closest to any English control)
    print(f"\n  B3: Most flattened untranslatables (closest nearest-English-neighbor)\n")
    print(f"  {'word':<20s} {'lang':>4s}  {'nearest_en':<12s}  {'nearest_d':>9s}")
    print("  " + "-" * 52)
    for r in unt_results[-10:]:
        print(f"  {r['word']:<20s} {r['lang']:>4s}  "
              f"{r['nearest_en']:<12s}  {r['nearest_d']:>9.3f}")

    # Controls for comparison
    ctrl_results = sorted(
        [r for r in results if r["category"] == "control"],
        key=lambda x: x["nearest_d"]
    )
    print(f"\n  B4: Controls with smallest nearest-English distance (sanity check)\n")
    print(f"  {'word':<20s} {'lang':>4s}  {'nearest_en':<12s}  {'nearest_d':>9s}")
    print("  " + "-" * 52)
    for r in ctrl_results[:8]:
        print(f"  {r['word']:<20s} {r['lang']:>4s}  "
              f"{r['nearest_en']:<12s}  {r['nearest_d']:>9.3f}")

    # ── Distribution plot ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4))
    for cat, color, label in [
        ("control",        "forestgreen", "Controls (exact translations)"),
        ("cultural_noun",  "darkorange",  "Cultural nouns"),
        ("untranslatable", "crimson",     "Untranslatables"),
    ]:
        vals = [r["nearest_d"] for r in results if r["category"] == cat]
        if vals:
            ax.hist(vals, bins=20, alpha=0.55, color=color, label=f"{label} (n={len(vals)})",
                    density=True)

    ax.set_xlabel("Nearest English-control cosine distance (untranslatability index)")
    ax.set_ylabel("Density")
    ax.set_title(f"Untranslatability index — {MODEL_SAFE_NAMES[model_key]}", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    safe = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    out_path = os.path.join(RESULTS_DIR, f"untranslatability_index_{safe}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Distribution plot saved to {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Cross-lingual d + untranslatability index.")
    parser.add_argument("--model", choices=["mbert", "xlmr", "llama3", "both", "all"],
                        default="both")
    parser.add_argument("--layer", type=int, default=6,
                        help="Primary layer for summary stats (default: 6)")
    args = parser.parse_args()

    models = ["mbert", "xlmr"] if args.model == "both" else [args.model]

    for model_key in models:
        print(f"\n{'='*65}")
        print(f"MODEL: {MODEL_SAFE_NAMES[model_key]}")
        print(f"{'='*65}")

        embs  = load_npz(model_key)
        d_en  = load_d_en_csv(model_key)

        print(f"Loaded {len(embs)} word embeddings from NPZ.")

        section_cross_lingual(embs, d_en, args.layer, model_key)
        section_untranslatability_index(embs, args.layer, model_key)


if __name__ == "__main__":
    main()
