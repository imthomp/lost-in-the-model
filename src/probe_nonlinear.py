"""
Linear vs. nonlinear probe comparison across all layers.

Tests the loss-vs-inaccessibility fork (litm-1 run2):
  - If cultural info exists at L1-2 in a nonlinear form that linear probes
    miss, kernel/MLP probes will show higher AUC there than logistic regression.
  - If all probes track together at L1-2, the information is genuinely absent.

For each layer, runs three probe types with StratifiedGroupKFold CV (grouped
by language, same split as probe_heldout.py):
  1. linear    -- LinearSVC with standard scaling (L2 penalty)
  2. rbf       -- RBF-kernel SVM (sklearn SVC, C=1.0, gamma='scale')
  3. mlp       -- MLPClassifier (64-unit hidden layer, relu, max_iter=500)

Metric: AUC (roc_auc), averaged across folds.

Uses existing embeddings NPZ -- CPU only, no GPU needed.

Output: results/probe_nonlinear_llama3.csv
  layer, probe_type, auc_mean, auc_std, n_folds

Run:
    python src/probe_nonlinear.py [--model meta-llama_Meta-Llama-3-8B]
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "words.csv"

CATEGORIES = {"untranslatable": 1, "control": 0}
N_SPLITS = 5
SEED = 42

DEFAULT_MODEL = "meta-llama_Meta-Llama-3-8B"


def load_words() -> list[dict]:
    import csv as _csv
    with open(DATA_FILE, newline="", encoding="utf-8") as f:
        return [r for r in _csv.DictReader(f) if r["category"] in CATEGORIES]


def load_embeddings(model: str) -> np.ndarray:
    emb_file = ROOT / "results" / f"embeddings_{model}.npz"
    if not emb_file.exists():
        raise FileNotFoundError(f"Embeddings not found: {emb_file}")
    return np.load(str(emb_file))


def build_xy(embs: np.ndarray, words: list[dict], layer_idx: int):
    X, y, groups = [], [], []
    for w in words:
        key = f"{w['word']}__{w['lang']}"
        if key not in embs:
            continue
        arr = embs[key]  # shape (num_layers, hidden_dim)
        X.append(arr[layer_idx])
        y.append(CATEGORIES[w["category"]])
        groups.append(w["lang"])
    return np.stack(X), np.array(y), np.array(groups)


def make_probes():
    linear = make_pipeline(
        StandardScaler(),
        CalibratedClassifierCV(LinearSVC(max_iter=2000, C=1.0), cv=3),
    )
    rbf = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=1.0, gamma="scale", probability=True),
    )
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=SEED),
    )
    return {"linear": linear, "rbf": rbf, "mlp": mlp}



def main(model: str = DEFAULT_MODEL) -> None:
    words = load_words()
    embs = load_embeddings(model)
    num_layers = next(iter(embs.values())).shape[0]
    print(f"Model {model}: {num_layers} layers, {len(words)} words", flush=True)

    probe_names = list(make_probes().keys())
    out_file = ROOT / "results" / f"probe_nonlinear_{model.replace('/', '_')}.csv"
    rows = []

    for layer_idx in range(num_layers):
        X, y, groups = build_xy(embs, words, layer_idx)
        if len(X) == 0:
            continue
        layer_num = layer_idx + 1
        layer_row = {}
        for name in probe_names:
            n_groups = len(set(groups))
            k = min(N_SPLITS, n_groups)
            sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
            aucs = []
            probes = make_probes()
            for train_idx, test_idx in sgkf.split(X, y, groups):
                X_tr, X_te = X[train_idx], X[test_idx]
                y_tr, y_te = y[train_idx], y[test_idx]
                if len(set(y_te)) < 2:
                    continue
                p = probes[name]
                p.fit(X_tr, y_tr)
                prob = p.predict_proba(X_te)[:, 1]
                aucs.append(roc_auc_score(y_te, prob))
            rows.append({
                "layer": layer_num,
                "probe_type": name,
                "auc_mean": float(np.mean(aucs)) if aucs else float("nan"),
                "auc_std": float(np.std(aucs)) if aucs else float("nan"),
                "n_folds": len(aucs),
            })

        if layer_num % 5 == 0 or layer_num == num_layers:
            print(f"  layer {layer_num}/{num_layers} done", flush=True)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["layer", "probe_type", "auc_mean", "auc_std", "n_folds"]
    with open(out_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows -> {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    main(model=args.model)
