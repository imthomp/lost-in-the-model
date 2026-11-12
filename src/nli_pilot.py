"""
Cross-lingual NLI pilot: behavioral signature of cultural semantic flattening.

If a multilingual model has flattened an untranslatable word W_native to its
approximate English anchor W_en, it should assign HIGH entailment probability
to (native sentence with W_native) → (English sentence with W_en), even
though the semantic relationship is genuinely only approximate (neutral).

For controls (exact translations), high entailment is CORRECT — the native
sentence really does entail its English translation.

The flattening signature: P(ent | untranslatable) ≈ P(ent | control).
A model that preserves cultural nuance would show: P(ent | untr) < P(ent | ctrl).

Design:
  premise   = native-language sentence (sent_idx=0, sentences.csv)
  hypothesis = English anchor sentence (anchor_sentences.csv)
  model     = joeddav/xlm-roberta-large-xnli (XLM-R-Large, XNLI fine-tuned)

Outputs:
  results/nli_pilot.csv    — per-pair scores
  results/nli_pilot.png    — violin + bar plot comparing P(ent) by category

Usage:
    python src/nli_pilot.py [--dry-run]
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

NLI_MODEL = "joeddav/xlm-roberta-large-xnli"


# ── Data loading ──────────────────────────────────────────────────────────────

def load_words(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_sentences(path: str) -> dict[tuple, str]:
    """Return {(word, lang): sentence} for sent_idx=0 only."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["sent_idx"]) == 0:
                out[(row["word"], row["lang"])] = row["sentence"]
    return out


def load_anchor_sentences(path: str) -> dict[str, str]:
    """Return {anchor_word: anchor_sentence}."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["anchor"]] = row["sentence"]
    return out


# ── NLI inference ─────────────────────────────────────────────────────────────

def load_nli_pipeline(device_id: int):
    from transformers import pipeline
    device = device_id if device_id >= 0 else -1
    print(f"Loading NLI model {NLI_MODEL} ...")
    pipe = pipeline(
        "zero-shot-classification",
        model=NLI_MODEL,
        device=device,
    )
    print("NLI model loaded.")
    return pipe


def nli_entailment_prob(pipe, premise: str, hypothesis: str) -> float:
    """Return P(entailment) for the (premise, hypothesis) pair."""
    result = pipe(
        premise,
        candidate_labels=["entailment", "neutral", "contradiction"],
        hypothesis_template="{}",
    )
    # result["labels"] and result["scores"] are sorted by score descending
    label_scores = dict(zip(result["labels"], result["scores"]))
    return label_scores.get("entailment", 0.0)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_nli_pilot(dry_run: bool) -> list[dict]:
    words_path   = os.path.join(DATA_DIR, "words.csv")
    sents_path   = os.path.join(DATA_DIR, "sentences.csv")
    anchors_path = os.path.join(DATA_DIR, "anchor_sentences.csv")

    words          = load_words(words_path)
    native_sents   = load_sentences(sents_path)
    anchor_sents   = load_anchor_sentences(anchors_path)

    # Only untranslatables and controls
    target_words = [w for w in words if w["category"] in ("untranslatable", "control")]
    print(f"Target words: {len(target_words)}")

    # Build pairs
    pairs = []
    skipped = 0
    for w in target_words:
        word, lang, anchor, category = w["word"], w["lang"], w["anchor"], w["category"]
        premise = native_sents.get((word, lang))
        hypothesis = anchor_sents.get(anchor)
        if not premise:
            print(f"  WARNING: no native sentence for ({word}, {lang}), skipping")
            skipped += 1
            continue
        if not hypothesis:
            print(f"  WARNING: no anchor sentence for anchor='{anchor}' ({word}), skipping")
            skipped += 1
            continue
        pairs.append({
            "word":       word,
            "lang":       lang,
            "anchor":     anchor,
            "category":   category,
            "premise":    premise,
            "hypothesis": hypothesis,
        })

    print(f"Pairs to score: {len(pairs)}  (skipped {skipped})")

    if dry_run:
        print("\n--dry-run: first 3 pairs:")
        for p in pairs[:3]:
            print(f"  [{p['category']}] {p['word']}({p['lang']})")
            print(f"    P: {p['premise']}")
            print(f"    H: {p['hypothesis']}")
        return []

    import torch
    device_id = 0 if torch.cuda.is_available() else -1
    pipe = load_nli_pipeline(device_id)

    rows = []
    for i, p in enumerate(pairs):
        p_ent = nli_entailment_prob(pipe, p["premise"], p["hypothesis"])
        row = {**p, "p_entailment": round(p_ent, 6)}
        rows.append(row)
        if (i + 1) % 20 == 0 or (i + 1) == len(pairs):
            print(f"  {i + 1}/{len(pairs)} scored")

    return rows


def print_summary(rows: list[dict]):
    if not rows:
        return
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["p_entailment"])

    print(f"\n{'='*60}")
    print("NLI pilot: P(entailment) by category")
    print(f"{'='*60}")
    for cat in ("untranslatable", "control"):
        vals = by_cat.get(cat, [])
        if not vals:
            continue
        print(f"\n  {cat} (n={len(vals)}):")
        print(f"    mean:   {np.mean(vals):.4f}")
        print(f"    median: {np.median(vals):.4f}")
        print(f"    std:    {np.std(vals):.4f}")

    u = np.array(by_cat.get("untranslatable", []))
    c = np.array(by_cat.get("control", []))
    if len(u) and len(c):
        diff = np.mean(u) - np.mean(c)
        print(f"\n  Δ (untr − ctrl): {diff:+.4f}")
        if diff > -0.02:
            print("  → Model assigns similar entailment to both groups.")
            print("    This is the flattening signature: it cannot distinguish")
            print("    approximate (untranslatable→anchor) from exact (control→anchor).")
        else:
            print("  → Controls show higher entailment, as expected if nuance is preserved.")

        # Quick permutation test
        combined = np.concatenate([u, c])
        obs_diff = np.mean(u) - np.mean(c)
        n_perm = 10000
        rng = np.random.default_rng(42)
        null = np.array([
            np.mean(rng.permutation(combined)[:len(u)]) -
            np.mean(rng.permutation(combined)[len(u):])
            for _ in range(n_perm)
        ])
        p_val = np.mean(null <= obs_diff)
        print(f"  permutation p (untr < ctrl): {p_val:.4f}")


def save_csv(rows: list[dict]):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "nli_pilot.csv")
    if not rows:
        return
    fieldnames = ["word", "lang", "anchor", "category", "premise", "hypothesis", "p_entailment"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {path}")


def save_plot(rows: list[dict]):
    if not rows:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["p_entailment"])

    cats   = [c for c in ("untranslatable", "control") if c in by_cat]
    colors = {"untranslatable": "crimson", "control": "steelblue"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Violin plot
    parts = ax1.violinplot(
        [by_cat[c] for c in cats],
        positions=range(len(cats)),
        showmedians=True,
    )
    for i, (pc, cat) in enumerate(zip(parts["bodies"], cats)):
        pc.set_facecolor(colors[cat])
        pc.set_alpha(0.7)
    ax1.set_xticks(range(len(cats)))
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("P(entailment)")
    ax1.set_title("NLI entailment probability\n(premise: native lang, hypothesis: English anchor)")
    ax1.set_ylim(0, 1)
    ax1.axhline(1/3, color="gray", linestyle="--", linewidth=0.8, label="chance (0.33)")
    ax1.legend(fontsize=8)

    # Bar plot with error bars
    means = [np.mean(by_cat[c]) for c in cats]
    sems  = [np.std(by_cat[c]) / np.sqrt(len(by_cat[c])) for c in cats]
    ax2.bar(cats, means, yerr=sems, color=[colors[c] for c in cats],
            alpha=0.8, capsize=6, width=0.4)
    ax2.set_ylabel("Mean P(entailment) ± SE")
    ax2.set_title("Flattening signature:\nuntranslatables ≈ controls under NLI")
    ax2.set_ylim(0, 1)

    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "nli_pilot.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out_path}")
    plt.close(fig)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="NLI pilot: behavioral signature of cultural semantic flattening."
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Print pairs without running NLI inference.")
    args = parser.parse_args()

    rows = run_nli_pilot(args.dry_run)
    if rows:
        print_summary(rows)
        save_csv(rows)
        save_plot(rows)

    print("\nNLI pilot complete.")


if __name__ == "__main__":
    main()
