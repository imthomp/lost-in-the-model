"""
Probing classifier with ablation on Llama-3-8B L26 representations.

Step 1: Train a linear probe (logistic regression) on Llama-3 L26 embeddings
        to predict untranslatable vs. control category.

Step 2: Extract the probe direction (decision boundary weight vector w).

Step 3: Ablate the probe direction from all native-word embeddings:
        x_ablated = x - (x · ŵ) * ŵ

Step 4: Recompute d_en using ablated native embeddings and ORIGINAL anchor
        embeddings (loaded from embeddings_anchors_{safe}.npz, produced by
        extract_embeddings.py --model llama3).

Step 5: Compare per-language Δ_L before and after ablation.
        If ablation reduces flattening (Δ_L moves toward zero), the probe
        direction IS the English-anchor direction -- causal identification.

Also reports:
  - Correlation between probe probability and d_en (does probe ≈ anchor dir?)
  - Train accuracy (linear separability)

Outputs:
  results/probe_ablation.csv   — per-word: probe_prob, d_en_orig, d_en_ablated, category
  results/probe_ablation.png   — scatter + per-language Δ_L comparison

Usage:
    python src/probe_ablation.py [--layer 26]
"""

import argparse
import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy import stats as sc

DATA_DIR    = "data"
RESULTS_DIR = "results"

MODEL_SAFE_DEFAULT = "xlm-roberta-large"


def load_npz(layer_idx, safe):
    """Return {(word, lang): embedding} at given 0-indexed layer."""
    path = os.path.join(RESULTS_DIR, f"embeddings_{safe}.npz")
    npz = np.load(path)
    out = {}
    for key in npz.keys():
        if "__" not in key:
            continue
        word, lang = key.split("__", 1)
        out[(word, lang)] = npz[key][layer_idx].astype(np.float32)
    return out


def load_anchor_npz(layer_idx, safe):
    """
    Return {anchor_word: embedding} at given 0-indexed layer.
    Loaded from embeddings_anchors_{safe}.npz (produced by extract_embeddings.py).
    """
    path = os.path.join(RESULTS_DIR, f"embeddings_anchors_{safe}.npz")
    if not os.path.exists(path):
        return None
    npz = np.load(path)
    out = {}
    for anchor in npz.keys():
        arr = npz[anchor]   # (num_layers, hidden_dim)
        if layer_idx < arr.shape[0]:
            out[anchor] = arr[layer_idx].astype(np.float32)
    return out


def load_d_en(layer, safe):
    """Load d_en at given 1-indexed layer."""
    path = os.path.join(RESULTS_DIR, f"d_en_{safe}.csv")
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


def train_probe(X, y):
    """
    Train L2-regularized logistic regression.
    Returns (weight_vector (d,), bias, sklearn_model).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)

    clf = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    clf.fit(X_sc, y)

    acc = clf.score(X_sc, y)
    return clf, scaler, acc


def ablate_direction(X, w):
    """Remove component along unit vector w from each row of X."""
    w_unit = w / (np.linalg.norm(w) + 1e-10)
    proj   = (X @ w_unit)[:, None] * w_unit[None, :]
    return X - proj


def cosine_distance(a, b):
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(1.0 - np.dot(a, b))


def run(layer_1indexed, safe=MODEL_SAFE_DEFAULT):
    layer_idx = layer_1indexed - 1  # 0-indexed

    print(f"Loading {safe} L{layer_1indexed} embeddings ...")
    embs       = load_npz(layer_idx, safe)
    anchor_embs = load_anchor_npz(layer_idx, safe)
    d_en       = load_d_en(layer_1indexed, safe)
    words      = load_words()

    has_anchors = anchor_embs is not None
    if not has_anchors:
        print("  NOTE: anchor embeddings not found — ablation will use proxy metric.")
        print(f"  Run extract_embeddings.py --model xlmr to generate anchor NPZ.")

    print(f"  {len(embs)} embeddings, {len(d_en)} d_en values")

    # Build feature matrix
    word_anchors = {(w["word"], w["lang"]): w["anchor"] for w in words}
    keys, X_list, y_list, d_list, A_list = [], [], [], [], []
    for w in words:
        key = (w["word"], w["lang"])
        anchor = w["anchor"]
        if key not in embs or key not in d_en:
            continue
        if has_anchors and anchor not in anchor_embs:
            continue
        keys.append(key)
        X_list.append(embs[key])
        y_list.append(1 if w["category"] == "untranslatable" else 0)
        d_list.append(d_en[key])
        if has_anchors:
            A_list.append(anchor_embs[anchor])

    X = np.stack(X_list)           # (n, hidden_dim)
    y = np.array(y_list)            # (n,) 1=untr, 0=ctrl
    d = np.array(d_list)            # (n,) d_en values
    A = np.stack(A_list) if has_anchors else None  # (n, hidden_dim) anchor embs

    n_untr = y.sum(); n_ctrl = len(y) - n_untr
    print(f"  n_untr={n_untr}  n_ctrl={n_ctrl}")

    # Train probe
    print("\nTraining linear probe ...")
    clf, scaler, train_acc = train_probe(X, y)
    probe_dir = clf.coef_[0]  # (4096,) — decision boundary direction

    probs = clf.predict_proba(scaler.transform(X))[:, 1]  # P(untranslatable)
    print(f"  Train accuracy: {train_acc:.4f}")
    print(f"  Probe direction norm: {np.linalg.norm(probe_dir):.4f}")

    # Correlation: probe probability vs d_en
    r_sp, p_sp = sc.spearmanr(probs, d)
    r_pe, p_pe = sc.pearsonr(probs, d)
    print(f"\n  Spearman ρ(probe_prob, d_en) = {r_sp:+.3f}  p={p_sp:.4f}")
    print(f"  Pearson  r(probe_prob, d_en) = {r_pe:+.3f}  p={p_pe:.4f}")
    if r_sp < 0 and p_sp < 0.05:
        print("  → Higher P(untranslatable) → lower d_en (closer to anchor)")
        print("    Probe captures the English-anchor direction. ✓")
    elif r_sp > 0 and p_sp < 0.05:
        print("  → Higher P(untranslatable) → higher d_en (unexpected direction)")
    else:
        print("  → No significant correlation between probe and d_en")

    # Ablation: remove probe direction, recompute d_en
    # The probe direction is in SCALED space — transform to original space first
    probe_dir_orig = probe_dir / (scaler.scale_ + 1e-10)

    print("\nAblating probe direction from native embeddings ...")
    X_abl = ablate_direction(X, probe_dir_orig)

    if has_anchors and A is not None:
        # PROPER ablation: recompute d_en with ablated native + original anchor
        d_en_abl = np.array([cosine_distance(X_abl[i], A[i]) for i in range(len(X_abl))])
        d_en_orig = d

        # Per-language Δ_L before and after
        by_lang = defaultdict(lambda: defaultdict(list))
        for i, (word, lang) in enumerate(keys):
            cat = "untranslatable" if y[i] else "control"
            by_lang[lang]["orig_" + cat].append(float(d_en_orig[i]))
            by_lang[lang]["abl_"  + cat].append(float(d_en_abl[i]))

        delta_orig_vals, delta_abl_vals = [], []
        for lang, cats in by_lang.items():
            u_o = cats.get("orig_untranslatable", [])
            c_o = cats.get("orig_control", [])
            u_a = cats.get("abl_untranslatable", [])
            c_a = cats.get("abl_control", [])
            if len(u_o) >= 2 and len(c_o) >= 2:
                delta_orig_vals.append(np.mean(u_o) - np.mean(c_o))
                delta_abl_vals.append(np.mean(u_a) - np.mean(c_a))

        print(f"\n  Per-language Δ_L before and after probe ablation ({len(delta_orig_vals)} languages):")
        mean_orig = np.mean(delta_orig_vals)
        mean_abl  = np.mean(delta_abl_vals)
        t_abl, p_abl = sc.ttest_rel(delta_orig_vals, delta_abl_vals)
        print(f"    mean Δ_L before ablation: {mean_orig:+.4f}")
        print(f"    mean Δ_L after  ablation: {mean_abl:+.4f}")
        print(f"    change: {mean_abl - mean_orig:+.4f}  t={t_abl:.3f}  p={p_abl:.4f}")
        if mean_abl > mean_orig and p_abl < 0.10:
            print("    → Ablation REDUCES flattening (Δ_L moves toward 0). ✓")
            print("      The probe direction IS the English-anchor direction:")
            print("      removing it from native embeddings makes them less English-anchored.")
        elif mean_abl < mean_orig:
            print("    → Ablation INCREASES flattening (unexpected direction).")
        else:
            print("    → Ablation has minimal effect on Δ_L.")

        # d_en change per word
        d_change = d_en_abl - d_en_orig
        t_dc, p_dc = sc.ttest_ind(d_change[y==1], d_change[y==0])
        print(f"\n  d_en change after ablation:")
        print(f"    untranslatable: {d_change[y==1].mean():+.4f}")
        print(f"    control:        {d_change[y==0].mean():+.4f}")
        print(f"    t={t_dc:.3f}  p={p_dc:.4f}")
        if d_change[y==1].mean() > d_change[y==0].mean() and p_dc < 0.05:
            print("    → Ablation increases d_en MORE for untranslatables.")
            print("      Probe direction specifically pulls untranslatables toward English.")

    else:
        # Proxy ablation: measure within-language word-word distance change
        print("  (No anchor embeddings — using within-language distance proxy)")
        by_lang_orig = defaultdict(lambda: defaultdict(list))
        by_lang_abl  = defaultdict(lambda: defaultdict(list))
        for i, (word, lang) in enumerate(keys):
            cat = "untr" if y[i] else "ctrl"
            by_lang_orig[lang][cat].append(X[i])
            by_lang_abl[lang][cat].append(X_abl[i])

        delta_orig_vals, delta_abl_vals = [], []
        for lang in sorted(by_lang_orig.keys()):
            u = by_lang_orig[lang]["untr"]; c = by_lang_orig[lang]["ctrl"]
            ua = by_lang_abl[lang]["untr"]; ca = by_lang_abl[lang]["ctrl"]
            if len(u) < 2 or len(c) < 2: continue
            def mean_cd(ems_u, ems_c):
                ds = [cosine_distance(eu, ec) for eu in ems_u[:5] for ec in ems_c[:5]]
                return float(np.mean(ds)) if ds else 0.0
            delta_orig_vals.append(mean_cd(u, c))
            delta_abl_vals.append(mean_cd(ua, ca))

        if delta_orig_vals:
            change = np.mean(delta_abl_vals) - np.mean(delta_orig_vals)
            print(f"    within-lang untr-ctrl distance: {np.mean(delta_orig_vals):.4f} → "
                  f"{np.mean(delta_abl_vals):.4f}  (change={change:+.4f})")

    proj_amounts = np.abs(X @ (probe_dir_orig / (np.linalg.norm(probe_dir_orig) + 1e-10)))
    untr_proj = proj_amounts[y == 1].mean()
    ctrl_proj  = proj_amounts[y == 0].mean()
    t_proj, p_proj = sc.ttest_ind(proj_amounts[y==1], proj_amounts[y==0])
    print(f"\n  Projection onto probe direction (original space):")
    print(f"    untranslatable: {untr_proj:.4f}  control: {ctrl_proj:.4f}  "
          f"t={t_proj:.3f}  p={p_proj:.4f}")

    # Orthogonality of the probe (flattening) direction vs the exact-translation
    # alignment direction (mean anchor-minus-control vector), in original space.
    cos_pa = angle_pa = None
    if has_anchors and A is not None:
        align_dir = (A[y == 0] - X[y == 0]).mean(axis=0)
        pu = probe_dir_orig / (np.linalg.norm(probe_dir_orig) + 1e-10)
        au = align_dir / (np.linalg.norm(align_dir) + 1e-10)
        cos_pa = abs(float(np.dot(pu, au)))
        angle_pa = float(np.degrees(np.arccos(np.clip(cos_pa, 0.0, 1.0))))
        print(f"\n  |cos(probe, alignment)| = {cos_pa:.3f}  angle = {angle_pa:.1f} deg")

        # Null comparison (reviewer #7): in d dims, random unit-vector pairs are
        # not at 90 deg exactly; they concentrate just below it. Quantify how far
        # the observed angle sits from that random-pair baseline so "near-
        # orthogonal" is anchored to the right null, not to 90 deg.
        dim = X.shape[1]
        rng_null = np.random.default_rng(0)
        Nn = 200000
        Ra = rng_null.standard_normal((Nn, dim)); Ra /= np.linalg.norm(Ra, axis=1, keepdims=True)
        Rb = rng_null.standard_normal((Nn, dim)); Rb /= np.linalg.norm(Rb, axis=1, keepdims=True)
        null_cos = np.abs(np.sum(Ra * Rb, axis=1))
        null_ang = np.degrees(np.arccos(np.clip(null_cos, 0.0, 1.0)))
        null_angle_mean = float(null_ang.mean())
        null_angle_std = float(null_ang.std())
        angle_z = float(cos_pa / (1.0 / np.sqrt(dim)))   # sigma below orthogonal
        shared_var_pct = float(cos_pa ** 2 * 100.0)
        null_p = float(np.mean(null_cos >= cos_pa))     # 0 if none exceed
        print(f"  null (random pairs, d={dim}): angle mean={null_angle_mean:.2f} deg "
              f"std={null_angle_std:.2f}; observed is {angle_z:.1f} sigma below orthogonal, "
              f"p<{max(null_p,1.0/Nn):.0e}; shared variance={shared_var_pct:.2f}%")

    # Summary of the exact scalars the paper cites (single source of truth for
    # build_paper_macros.py). Only emitted when the proper-ablation branch ran.
    if has_anchors and A is not None:
        summary = {
            "model": safe, "layer": layer_1indexed,
            "spearman_prob_den": float(r_sp), "spearman_p": float(p_sp),
            "cos_probe_align": cos_pa, "angle_probe_align_deg": angle_pa,
            "null_angle_mean_deg": null_angle_mean, "null_angle_std_deg": null_angle_std,
            "angle_z_sigma": angle_z, "shared_var_pct": shared_var_pct,
            "dL_before_ablation": float(mean_orig),
            "dL_after_ablation": float(mean_abl),
            "p_ablation_paired": float(p_abl),
            "train_acc": float(train_acc),
            "null_p_upper": float(max(null_p, 1.0 / Nn)),
            "proj_probe_untr": float(untr_proj),
            "proj_probe_ctrl": float(ctrl_proj),
            "n_langs_ablation": len(delta_orig_vals),
            "p_den_change_untr_vs_ctrl": float(p_dc),
            "den_change_untr": float(d_change[y == 1].mean()),
            "den_change_ctrl": float(d_change[y == 0].mean()),
        }
        spath = os.path.join(RESULTS_DIR, "probe_ablation_summary.json")
        with open(spath, "w") as fh:
            json.dump(summary, fh, indent=2)
        print(f"Saved {spath}")

    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    for i, (word, lang) in enumerate(keys):
        rows.append({
            "word": word, "lang": lang,
            "category": "untranslatable" if y[i] else "control",
            "layer": layer_1indexed,
            "probe_prob": round(float(probs[i]), 6),
            "d_en": round(float(d[i]), 6),
            "proj_onto_probe": round(float(proj_amounts[i]), 6),
        })

    path = os.path.join(RESULTS_DIR, "probe_ablation.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["word", "lang", "category", "layer",
                           "probe_prob", "d_en", "proj_onto_probe"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {path}")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = {"untranslatable": "crimson", "control": "steelblue"}
    for cat, color in colors.items():
        mask = [(r["category"] == cat) for r in rows]
        ax1.scatter(
            [r["probe_prob"] for r, m in zip(rows, mask) if m],
            [r["d_en"]       for r, m in zip(rows, mask) if m],
            color=color, alpha=0.5, s=20, label=cat)
    ax1.set_xlabel("P(untranslatable) from probe")
    ax1.set_ylabel(f"d_en at L{layer_1indexed}")
    ax1.set_title(f"Probe probability vs d_en — Llama-3 L{layer_1indexed}\n"
                  f"ρ={r_sp:+.3f}  p={p_sp:.4f}")
    ax1.legend(fontsize=8)

    ax2.hist([r["proj_onto_probe"] for r in rows if r["category"]=="untranslatable"],
             bins=20, alpha=0.6, color="crimson", density=True,
             label=f"untr (μ={untr_proj:.3f})")
    ax2.hist([r["proj_onto_probe"] for r in rows if r["category"]=="control"],
             bins=20, alpha=0.6, color="steelblue", density=True,
             label=f"ctrl (μ={ctrl_proj:.3f})")
    ax2.set_xlabel("Projection onto probe direction")
    ax2.set_ylabel("Density")
    ax2.set_title(f"Probe direction captures group difference\n"
                  f"t={t_proj:.3f}  p={p_proj:.4f}")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "probe_ablation.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)

    print("\nProbe ablation analysis complete.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=18,
                        help="1-indexed layer (default: 18 = XLM-R peak)")
    parser.add_argument("--model", default=MODEL_SAFE_DEFAULT,
                        help="Model safe name (default: xlm-roberta-large)")
    args = parser.parse_args()
    run(args.layer, args.model)


if __name__ == "__main__":
    main()
