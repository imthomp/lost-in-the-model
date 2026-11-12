"""
FDR correction for per-layer significance tests.

The existing stats CSVs report permutation p-values for each layer
independently. Reporting "N/M layers significant" without correction
overstates reliability due to multiple comparisons (12–32 tests per model).

This script applies Benjamini-Hochberg FDR correction within each model
and reports both uncorrected and corrected layer counts.

Outputs:
  results/stats_fdr_corrected.csv  — all layers, all models, with q-values
  Console: comparison table
"""

import csv
import os
import numpy as np
from collections import defaultdict

RESULTS_DIR = "results"

MODEL_INFO = {
    "bert-base-multilingual-cased": ("mBERT",         12),
    "xlm-roberta-large":            ("XLM-R Large",   24),
    "meta-llama_Meta-Llama-3-8B":   ("Llama-3-8B",    32),
    "CohereForAI_aya-expanse-8b":   ("Aya Expanse 8B",32),
}


def load_stats(safe_name):
    path = os.path.join(RESULTS_DIR, f"stats_{safe_name}.csv")
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "layer":    int(r["layer"]),
                "delta":    float(r["delta"]),
                "ci_lo":    float(r["ci_lo"]),
                "ci_hi":    float(r["ci_hi"]),
                "p_perm":   float(r["p_perm"]),
                "cohens_d": float(r["cohens_d"]),
                "n_pairs":  int(r["n_pairs"]),
            })
    return sorted(rows, key=lambda x: x["layer"])


def bh_fdr(p_values):
    """
    Benjamini-Hochberg FDR correction.
    Returns array of q-values (adjusted p-values) same length as input.
    """
    n = len(p_values)
    p = np.array(p_values, dtype=float)
    order = np.argsort(p)
    ranked = np.empty(n)
    ranked[order] = np.arange(1, n + 1)

    q = p * n / ranked
    # Enforce monotonicity from the right
    q_adj = np.minimum.accumulate(q[order][::-1])[::-1]
    result = np.empty(n)
    result[order] = q_adj
    return np.minimum(result, 1.0)


def run():
    all_rows = []

    print(f"\n{'Model':<20} {'Layers':>6} {'p<0.05 (raw)':>13} "
          f"{'q<0.05 (BH)':>12} {'q<0.01 (BH)':>12}  Peak |d|")
    print("-" * 75)

    for safe_name, (label, n_layers) in MODEL_INFO.items():
        path = os.path.join(RESULTS_DIR, f"stats_{safe_name}.csv")
        if not os.path.exists(path):
            print(f"  {label}: file not found, skipping")
            continue

        rows = load_stats(safe_name)
        p_vals = [r["p_perm"] for r in rows]
        q_vals = bh_fdr(p_vals)

        sig_raw  = sum(p < 0.05 for p in p_vals)
        sig_q05  = sum(q < 0.05 for q in q_vals)
        sig_q01  = sum(q < 0.01 for q in q_vals)
        peak_d   = max(abs(r["cohens_d"]) for r in rows)

        print(f"  {label:<18} {n_layers:>6} {sig_raw:>10}/{n_layers} "
              f"{sig_q05:>9}/{n_layers} {sig_q01:>9}/{n_layers}  {peak_d:.3f}")

        for r, q in zip(rows, q_vals):
            all_rows.append({
                "model":     safe_name,
                "label":     label,
                "layer":     r["layer"],
                "n_layers":  n_layers,
                "delta":     round(r["delta"], 6),
                "ci_lo":     round(r["ci_lo"], 6),
                "ci_hi":     round(r["ci_hi"], 6),
                "p_perm":    round(r["p_perm"], 6),
                "q_bh":      round(float(q), 6),
                "cohens_d":  round(r["cohens_d"], 6),
                "n_pairs":   r["n_pairs"],
                "sig_raw":   int(r["p_perm"] < 0.05),
                "sig_q05":   int(q < 0.05),
                "sig_q01":   int(q < 0.01),
            })

    print()
    print("Note: BH FDR applied within each model across all layers.")
    print("Headline should use q<0.05 counts, not raw p<0.05 layer counts.")

    # Show which layers survive correction for each model
    print()
    for label in [v[0] for v in MODEL_INFO.values()]:
        model_rows = [r for r in all_rows if r["label"] == label]
        if not model_rows:
            continue
        survived = [r for r in model_rows if r["sig_q05"]]
        dropped  = [r for r in model_rows if r["sig_raw"] and not r["sig_q05"]]
        print(f"  {label}: {len(survived)}/{model_rows[0]['n_layers']} layers "
              f"survive FDR q<0.05")
        if dropped:
            dropped_layers = [r["layer"] for r in dropped]
            print(f"    Dropped by FDR: L{dropped_layers}")
        # Peak layer (most negative or positive delta)
        peak = min(model_rows, key=lambda r: r["delta"]) if label != "Aya Expanse 8B" \
               else max(model_rows, key=lambda r: r["delta"])
        peak_sig = "✓ survives" if peak["sig_q05"] else "✗ dropped by FDR"
        print(f"    Peak layer L{peak['layer']}: Δ={peak['delta']:+.4f}  "
              f"d={peak['cohens_d']:.3f}  q={peak['q_bh']:.4f}  {peak_sig}")

    # Save
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "stats_fdr_corrected.csv")
    fieldnames = ["model", "label", "layer", "n_layers", "delta", "ci_lo", "ci_hi",
                  "p_perm", "q_bh", "cohens_d", "n_pairs", "sig_raw", "sig_q05", "sig_q01"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nSaved {out_path}")
    print("\nFDR correction complete.")


if __name__ == "__main__":
    run()
