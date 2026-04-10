"""
Linear probing classifiers for cultural semantic flattening.

Two probes, run at every layer:

  Probe 1 — Category (untranslatable vs. control)
    Binary logistic regression trained on word embeddings.
    If flattening is real, the classifier should detect a systematic
    geometric difference: untranslatables sit in a different region
    of embedding space than controls (closer to English).
    LOO-CV accuracy reported per layer.

  Probe 2 — Language-of-origin
    Multiclass logistic regression: predict which language a word
    came from, given only its embedding.
    Trained and evaluated separately on:
      (a) controls  — exact translations maintain language geometry
      (b) untranslatables — flattened toward English, should lose
                            language-specific geometry
    Prediction: accuracy(controls) >> accuracy(untranslatables) at
    mid-layers, where flattening peaks.
    The gap between the two accuracy curves is the probe's measure
    of how much language information is erased by flattening.

Usage:
    python src/probing.py [--model mbert|xlmr|both] [--layer 6]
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

DATA_DIR = "data"
RESULTS_DIR = "results"

MODEL_SAFE_NAMES = {
    "mbert": "bert-base-multilingual-cased",
    "xlmr":  "xlm-roberta-large",
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_npz(model_key: str) -> dict:
    safe = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    path = os.path.join(RESULTS_DIR, f"embeddings_{safe}.npz")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Run extract_embeddings.py first.")
        sys.exit(1)
    raw = np.load(path)
    out = {}
    for key in raw.files:
        word, lang = key.split("__", 1)
        out[(word, lang)] = raw[key]  # (num_layers, hidden_dim)
    return out


def load_words() -> list[dict]:
    path = os.path.join(DATA_DIR, "words.csv")
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ── Probe helpers ─────────────────────────────────────────────────────────────

def loo_cv_accuracy(X: np.ndarray, y: np.ndarray,
                    C: float = 1.0, max_iter: int = 1000) -> float:
    """Leave-one-out cross-validation accuracy for logistic regression."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    n = len(y)
    if n < 2 or len(set(y)) < 2:
        return float("nan")

    correct = 0
    for i in range(n):
        X_train = np.concatenate([X[:i], X[i+1:]])
        y_train = np.concatenate([y[:i], y[i+1:]])
        X_test  = X[i:i+1]
        y_test  = y[i]

        if len(set(y_train)) < 2:
            continue

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        clf = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs")
        clf.fit(X_train, y_train)
        if clf.predict(X_test)[0] == y_test:
            correct += 1

    return correct / n


def majority_baseline(y: np.ndarray) -> float:
    counts = np.bincount(y.astype(int))
    return counts.max() / len(y)


# ── Probe 1: Category (untranslatable vs. control) ───────────────────────────

def probe_category(embs: dict, words: list[dict], model_key: str):
    print("\n" + "=" * 65)
    print("PROBE 1: Category — untranslatable vs. control")
    print("  Linear probe at each layer. LOO-CV accuracy.")
    print("  Chance = 0.50. High accuracy = geometric separation exists.")
    print("  (Flattening predicts separation: unt pulled toward English,")
    print("   controls stay further away → linearly separable.)")
    print("=" * 65)

    # Build word list: untranslatable=1, control=0
    cat_words = [w for w in words
                 if w["category"] in ("untranslatable", "control")
                 and (w["word"], w["lang"]) in embs]
    labels = np.array([1 if w["category"] == "untranslatable" else 0
                       for w in cat_words])

    num_layers = next(iter(embs.values())).shape[0]
    accs = []

    print(f"\n  n_untranslatable={sum(labels==1)}  n_control={sum(labels==0)}")
    print(f"  Majority baseline = {majority_baseline(labels):.3f}\n")
    print(f"  {'layer':>6s}  {'LOO-CV acc':>10s}  {'vs. chance':>10s}")
    print("  " + "-" * 30)

    for layer in range(1, num_layers + 1):
        X = np.stack([embs[(w["word"], w["lang"])][layer - 1]
                      for w in cat_words])
        acc = loo_cv_accuracy(X, labels)
        accs.append(acc)
        marker = "  ←" if not np.isnan(acc) and acc > 0.65 else ""
        print(f"  L{layer:02d}    {acc:>10.3f}  {acc - 0.5:>+10.3f}{marker}")

    return accs, num_layers


# ── Probe 2: Language-of-origin ───────────────────────────────────────────────

def probe_language(embs: dict, words: list[dict], category: str,
                   model_key: str, num_layers: int) -> list[float]:
    """Run language-of-origin probe for one category. Returns LOO-CV accs by layer."""
    cat_words = [w for w in words
                 if w["category"] == category
                 and (w["word"], w["lang"]) in embs]

    # Encode languages as integers
    langs = sorted(set(w["lang"] for w in cat_words))
    lang2id = {l: i for i, l in enumerate(langs)}
    labels = np.array([lang2id[w["lang"]] for w in cat_words])

    accs = []
    for layer in range(1, num_layers + 1):
        X = np.stack([embs[(w["word"], w["lang"])][layer - 1]
                      for w in cat_words])
        acc = loo_cv_accuracy(X, labels)
        accs.append(acc)

    n_langs = len(langs)
    chance = 1.0 / n_langs
    return accs, chance, n_langs


def section_language_probe(embs: dict, words: list[dict], model_key: str,
                            target_layer: int):
    print("\n" + "=" * 65)
    print("PROBE 2: Language-of-origin — controls vs. untranslatables")
    print("  Multiclass logistic regression. LOO-CV accuracy.")
    print("  Prediction: acc(controls) > acc(untranslatables) at mid-layers.")
    print("  A gap means flattening has erased language-specific geometry.")
    print("=" * 65)

    num_layers = next(iter(embs.values())).shape[0]

    unt_accs,  unt_chance,  n_unt_langs  = probe_language(
        embs, words, "untranslatable", model_key, num_layers)
    ctrl_accs, ctrl_chance, n_ctrl_langs = probe_language(
        embs, words, "control",        model_key, num_layers)

    print(f"\n  Languages (unt):  {n_unt_langs}   chance = {unt_chance:.3f}")
    print(f"  Languages (ctrl): {n_ctrl_langs}  chance = {ctrl_chance:.3f}\n")
    print(f"  {'layer':>6s}  {'ctrl_acc':>9s}  {'unt_acc':>9s}  {'gap(ctrl-unt)':>13s}")
    print("  " + "-" * 42)

    for layer in range(1, num_layers + 1):
        c = ctrl_accs[layer - 1]
        u = unt_accs[layer - 1]
        gap = c - u if not (np.isnan(c) or np.isnan(u)) else float("nan")
        marker = "  ← peak gap" if not np.isnan(gap) and gap == max(
            (ctrl_accs[i] - unt_accs[i]
             for i in range(num_layers)
             if not np.isnan(ctrl_accs[i]) and not np.isnan(unt_accs[i])),
            default=float("-inf")
        ) else ""
        print(f"  L{layer:02d}    {c:>9.3f}  {u:>9.3f}  {gap:>+13.3f}{marker}")

    # Summary at target layer
    c_tgt = ctrl_accs[target_layer - 1]
    u_tgt = unt_accs[target_layer - 1]
    print(f"\n  At L{target_layer}: ctrl={c_tgt:.3f}  unt={u_tgt:.3f}  "
          f"gap={c_tgt - u_tgt:+.3f}")
    if c_tgt > u_tgt:
        print("  → Controls retain more language geometry: flattening erases "
              "language identity in untranslatables.")
    else:
        print("  → No language-probe gap at this layer.")

    return ctrl_accs, unt_accs, unt_chance


# ── Plotting ──────────────────────────────────────────────────────────────────

def save_probe_plot(cat_accs: list, ctrl_accs: list, unt_accs: list,
                    unt_chance: float, model_key: str):
    num_layers = len(cat_accs)
    layers = list(range(1, num_layers + 1))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7))
    model_name = MODEL_SAFE_NAMES[model_key]

    # Top: category probe
    ax1.plot(layers, cat_accs, color="steelblue", linewidth=1.8,
             label="LOO-CV accuracy")
    ax1.axhline(0.5, color="gray", linewidth=0.9, linestyle="--",
                label="Chance (0.50)")
    ax1.set_ylabel("Accuracy")
    ax1.set_title(f"Probe 1: untranslatable vs. control — {model_name}", fontsize=10)
    ax1.legend(fontsize=8)
    ax1.set_ylim(0.3, 1.0)
    ax1.set_xticks(layers)
    ax1.set_xticklabels([])

    # Bottom: language-of-origin probe
    ax2.plot(layers, ctrl_accs, color="forestgreen", linewidth=1.8,
             linestyle="--", label="Controls")
    ax2.plot(layers, unt_accs,  color="crimson",     linewidth=1.8,
             label="Untranslatables")
    ax2.axhline(unt_chance, color="gray", linewidth=0.9, linestyle=":",
                label=f"Chance ({unt_chance:.2f})")
    ax2.set_xlabel("Layer")
    ax2.set_ylabel("Language-of-origin accuracy")
    ax2.set_title("Probe 2: language-of-origin (gap = language geometry erased by flattening)",
                  fontsize=10)
    ax2.legend(fontsize=8)
    ax2.set_xticks(layers)

    fig.tight_layout()
    safe = MODEL_SAFE_NAMES[model_key].replace("/", "_")
    out_path = os.path.join(RESULTS_DIR, f"probing_{safe}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved to {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Linear probing classifiers.")
    parser.add_argument("--model", choices=["mbert", "xlmr", "both"], default="both")
    parser.add_argument("--layer", type=int, default=6,
                        help="Target layer for summary stats (default: 6)")
    args = parser.parse_args()

    models = ["mbert", "xlmr"] if args.model == "both" else [args.model]
    words  = load_words()

    for model_key in models:
        print(f"\n{'='*65}")
        print(f"MODEL: {MODEL_SAFE_NAMES[model_key]}")
        print(f"{'='*65}")

        embs = load_npz(model_key)

        # mBERT: only mbert_ok words
        if model_key == "mbert":
            active = {w["word"] for w in words if w["mbert_ok"] == "1"}
            embs_filtered = {k: v for k, v in embs.items() if k[0] in active}
        else:
            embs_filtered = embs

        cat_accs, num_layers = probe_category(embs_filtered, words, model_key)
        ctrl_accs, unt_accs, unt_chance = section_language_probe(
            embs_filtered, words, model_key, args.layer)
        save_probe_plot(cat_accs, ctrl_accs, unt_accs, unt_chance, model_key)


if __name__ == "__main__":
    main()
