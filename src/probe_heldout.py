"""
Held-out probing with a Hewitt--Liang control task and selectivity.

Replaces the train-accuracy=1.0 reporting in probe_ablation.py with proper
generalization estimates. A linear probe that separates untranslatable vs.
control at train acc = 1.0 in 4096-d space on ~188 points is the textbook
signature of overfitting; what licenses a generalization claim is held-out
TEST accuracy that exceeds a random-label CONTROL task (selectivity > 0).

For each layer we report:

  1. test_acc_strat  — 5-fold stratified CV test accuracy (within-distribution
                       generalization: can the probe classify held-out words?).
  2. test_acc_group  — StratifiedGroupKFold grouped BY LANGUAGE test accuracy
                       (the strong test: does the untranslatable/control
                       distinction transfer to entirely held-out languages?).
  3. control_acc     — same stratified CV but on a random balanced relabeling
                       of the WORD TYPES (Hewitt & Liang control task). A probe
                       with real linguistic content should do markedly better
                       on the real task than on this memorization control.
  4. selectivity     — test_acc_strat - control_acc. This is the quantity that
                       supports a "the probe found real structure" claim.

We also recompute the probe-probability vs d_en correlation using OUT-OF-FOLD
predictions (so the correlation is not circular / in-sample).

Runs on existing embeddings_{safe}.npz — CPU only, no GPU.

Usage:
    python src/probe_heldout.py --model meta-llama_Llama-3.1-8B --layer 26
    python src/probe_heldout.py --model all          # sweep all models, all layers
"""

import argparse
import csv
import os
import numpy as np
from collections import defaultdict
from scipy import stats as sc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict

DATA_DIR    = "data"
RESULTS_DIR = "results"

# safe names match the embeddings_{safe}.npz files on disk
ALL_MODELS = [
    "bert-base-multilingual-cased",
    "xlm-roberta-large",
    "meta-llama_Meta-Llama-3-8B",
    "meta-llama_Llama-3.1-8B",
    "CohereForAI_aya-expanse-8b",
]
# layer highlighted in the paper's mechanistic section, per model
HIGHLIGHT_LAYER = {
    "meta-llama_Llama-3.1-8B":   26,
    "meta-llama_Meta-Llama-3-8B": 26,
    "xlm-roberta-large":         18,
    "bert-base-multilingual-cased": 11,
    "CohereForAI_aya-expanse-8b": 30,
}


def load_words():
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        return [r for r in csv.DictReader(f)
                if r["category"] in ("untranslatable", "control")]


def load_npz_all_layers(safe):
    """Return {(word, lang): (num_layers, hidden)} array."""
    path = os.path.join(RESULTS_DIR, f"embeddings_{safe}.npz")
    npz = np.load(path)
    out = {}
    for key in npz.keys():
        if "__" not in key:
            continue
        word, lang = key.split("__", 1)
        out[(word, lang)] = npz[key]
    return out


def build_xy(embs, words, layer_idx):
    """Return X (n,hidden), y (n,), groups (n, lang str) at a 0-indexed layer."""
    X, y, groups = [], [], []
    for w in words:
        key = (w["word"], w["lang"])
        if key not in embs:
            continue
        arr = embs[key]
        if layer_idx >= arr.shape[0]:
            continue
        X.append(arr[layer_idx].astype(np.float32))
        y.append(1 if w["category"] == "untranslatable" else 0)
        groups.append(w["lang"])
    return np.stack(X), np.array(y), np.array(groups)


def make_probe():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    )


def cv_test_accuracy(X, y, groups=None, n_splits=5, grouped=False, seed=42):
    """Mean test accuracy over CV folds. Grouped=True holds out whole languages."""
    if grouped:
        n_groups = len(set(groups))
        k = min(n_splits, n_groups)
        if k < 2:
            return float("nan")
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        split_iter = splitter.split(X, y, groups)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(X, y)

    accs = []
    for tr, te in split_iter:
        if len(set(y[tr])) < 2:
            continue
        clf = make_probe()
        clf.fit(X[tr], y[tr])
        accs.append(clf.score(X[te], y[te]))
    return float(np.mean(accs)) if accs else float("nan")


def control_task_accuracy(X, y, n_splits=5, n_repeats=5, seed=42):
    """
    Hewitt-Liang control: random balanced relabeling of the SAME points,
    averaged over n_repeats random assignments. Measures how well the probe
    memorizes an arbitrary partition of equal class sizes.
    """
    rng = np.random.default_rng(seed)
    n_pos = int(y.sum())
    n = len(y)
    accs = []
    for _ in range(n_repeats):
        y_rand = np.zeros(n, dtype=int)
        y_rand[rng.choice(n, size=n_pos, replace=False)] = 1
        accs.append(cv_test_accuracy(X, y_rand, n_splits=n_splits, grouped=False, seed=seed))
    return float(np.nanmean(accs))


def oof_probe_prob(X, y, n_splits=5, seed=42):
    """Out-of-fold P(untranslatable) for each point (non-circular)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return cross_val_predict(make_probe(), X, y, cv=skf, method="predict_proba")[:, 1]


def load_d_en(safe, layer):
    path = os.path.join(RESULTS_DIR, f"d_en_{safe}.csv")
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) == layer:
                out[(r["word"], r["lang"])] = float(r["d_en"])
    return out


def run_model(safe, words):
    embs = load_npz_all_layers(safe)
    num_layers = next(iter(embs.values())).shape[0]
    n_total = sum(1 for w in words if (w["word"], w["lang"]) in embs)
    print(f"\n{'='*70}\nMODEL: {safe}   ({n_total} words, {num_layers} layers)\n{'='*70}")
    print(f"  {'L':>3s}  {'n':>4s}  {'test_strat':>10s}  {'test_group':>10s}  "
          f"{'control':>8s}  {'select.':>8s}")
    print("  " + "-" * 56)

    rows = []
    hl = HIGHLIGHT_LAYER.get(safe)
    for layer in range(1, num_layers + 1):
        X, y, groups = build_xy(embs, words, layer - 1)
        if len(y) < 10 or len(set(y)) < 2:
            continue
        acc_strat = cv_test_accuracy(X, y, grouped=False)
        acc_group = cv_test_accuracy(X, y, groups=groups, grouped=True)
        ctrl_acc  = control_task_accuracy(X, y)
        select    = acc_strat - ctrl_acc
        mark = "  <- highlight" if layer == hl else ""
        print(f"  L{layer:02d}  {len(y):>4d}  {acc_strat:>10.3f}  {acc_group:>10.3f}  "
              f"{ctrl_acc:>8.3f}  {select:>+8.3f}{mark}")
        rows.append({
            "model": safe, "layer": layer, "n": len(y),
            "test_acc_strat": round(acc_strat, 4),
            "test_acc_group": round(acc_group, 4),
            "control_acc":    round(ctrl_acc, 4),
            "selectivity":    round(select, 4),
        })

    # Out-of-fold probe-prob vs d_en at the highlighted layer
    if hl is not None and hl <= num_layers:
        X, y, groups = build_xy(embs, words, hl - 1)
        d_en = load_d_en(safe, hl)
        keys = [(w["word"], w["lang"]) for w in words
                if (w["word"], w["lang"]) in embs]
        # rebuild keys in the same order as build_xy
        ordered_keys = [(w["word"], w["lang"]) for w in words
                        if (w["word"], w["lang"]) in embs
                        and (hl - 1) < embs[(w["word"], w["lang"])].shape[0]]
        if d_en and len(ordered_keys) == len(y):
            probs = oof_probe_prob(X, y)
            d_vals = np.array([d_en.get(k, np.nan) for k in ordered_keys])
            m = ~np.isnan(d_vals)
            if m.sum() > 5:
                r_sp, p_sp = sc.spearmanr(probs[m], d_vals[m])
                print(f"\n  [L{hl}] OUT-OF-FOLD probe_prob vs d_en: "
                      f"rho={r_sp:+.3f}  p={p_sp:.4g}  (n={int(m.sum())})")
                for row in rows:
                    if row["layer"] == hl:
                        row["oof_rho_d_en"] = round(float(r_sp), 4)
                        row["oof_rho_p"]    = round(float(p_sp), 6)
    return rows


def save_csv(all_rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "probe_heldout.csv")
    fields = ["model", "layer", "n", "test_acc_strat", "test_acc_group",
              "control_acc", "selectivity", "oof_rho_d_en", "oof_rho_p"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"\nSaved {path}")


def save_plot(all_rows):
    by_model = defaultdict(list)
    for r in all_rows:
        by_model[r["model"]].append(r)
    fig, ax = plt.subplots(figsize=(9, 5))
    for safe, rows in by_model.items():
        rows = sorted(rows, key=lambda r: r["layer"])
        xs = [r["layer"] / max(rr["layer"] for rr in rows) for r in rows]  # normalized depth
        ax.plot(xs, [r["selectivity"] for r in rows], marker=".", label=safe, linewidth=1.4)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Normalized layer depth")
    ax.set_ylabel("Probe selectivity (test_acc - control_acc)")
    ax.set_title("Held-out probe selectivity by depth\n(>0 = probe captures real structure)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "probe_heldout.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all",
                    help="safe model name (e.g. meta-llama_Llama-3.1-8B) or 'all'")
    ap.add_argument("--layer", type=int, default=None,
                    help="override highlight layer for the chosen model")
    args = ap.parse_args()

    words = load_words()
    models = ALL_MODELS if args.model == "all" else [args.model]
    if args.layer is not None and args.model != "all":
        HIGHLIGHT_LAYER[args.model] = args.layer

    all_rows = []
    for safe in models:
        if not os.path.exists(os.path.join(RESULTS_DIR, f"embeddings_{safe}.npz")):
            print(f"[skip] no embeddings for {safe}")
            continue
        all_rows.extend(run_model(safe, words))

    save_csv(all_rows)
    save_plot(all_rows)
    print("\nHeld-out probe analysis complete.")


if __name__ == "__main__":
    main()
