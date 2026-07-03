"""
Lexical confound analysis for Δ_L.

Tests whether the flattening effect (untranslatables closer to English
anchors than controls) survives controlling for lexical properties that
plausibly differ between the two groups:

  1. anchor_pos         — POS of English anchor (noun/verb/adj/other),
                          from WordNet. Reviewer concern: untranslatables
                          may be predominantly nouns while controls vary.
  2. anchor_length      — character length of English anchor word.
  3. anchor_n_synsets   — WordNet polysemy (sense count) of anchor.
                          High polysemy → more ambiguous anchor → possibly
                          harder to localize d_en.
  4. native_length      — character length of native word.
  5. anchor_freq        — Zipf frequency of English anchor (from existing
                          freq_confound CSV). Already shown to work AGAINST
                          the main finding (controls have higher freq);
                          included here for completeness.

Analysis:
  (A) Descriptive comparison of each confound by category
  (B) Spearman correlation of each confound with d_en at peak layer
  (C) OLS regression: d_en ~ category + all confounds (within each model,
      at peak layer). If the category coefficient survives, the effect is
      not explained by these lexical properties.
  (D) Mixed-effects regression: same as C but with random intercepts for
      language to account for non-independence within language.

Concreteness: Brysbaert et al. (2014) norms loaded from
data/concreteness_brysbaert.csv (downloaded from Springer supplemental).
Abstract words score near 1; concrete words near 5.

Critical analysis note: the main claim is WITHIN-LANGUAGE (Δ_L is
negative per language). The OLS regression across all languages can be
confounded by language-level baselines. Analysis E adds a within-language
regression: for each language, compute the confound DIFFERENCE between
untranslatable and control groups, then regress per-language Δ_L against
those differences. This is the correct test.

Uses mBERT (peak layer 6) and Llama-3 (peak layer 1) as representative models.

Outputs:
  results/lexical_confounds.csv     — per word: confound values + d_en
  results/lexical_confounds.png     — confound distributions + regression plot
"""

import csv
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR    = "data"
RESULTS_DIR = "results"

MODELS = {
    "mbert":  {"safe": "bert-base-multilingual-cased",  "peak_layer": 6},
    "llama3": {"safe": "meta-llama_Meta-Llama-3-8B",     "peak_layer": 1},
}

FREQ_CSV = {
    "mbert":  "freq_confound_bert-base-multilingual-cased.csv",
    "llama3": "freq_confound_meta-llama_Meta-Llama-3-8B.csv",
}

CONCRETENESS_CSV = os.path.join(DATA_DIR, "concreteness_brysbaert.csv")

# per-model summary of the exact scalars the paper cites (SSOT for macros)
SUMMARY = {}


def load_words():
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        return [r for r in csv.DictReader(f)
                if r["category"] in ("untranslatable", "control")]


def load_d_en(safe, layer):
    path = os.path.join(RESULTS_DIR, f"d_en_{safe}.csv")
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) == layer:
                out[(r["word"], r["lang"])] = float(r["d_en"])
    return out


def load_concreteness():
    """Return {word: conc_mean} from Brysbaert et al. (2014)."""
    out = {}
    if not os.path.exists(CONCRETENESS_CSV):
        return out
    with open(CONCRETENESS_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["word"].lower()] = float(r["conc_mean"])
    return out


def load_anchor_freq(model_key):
    path = os.path.join(RESULTS_DIR, FREQ_CSV[model_key])
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["word"], r["lang"])
            try:
                out[key] = float(r["anchor_freq"])
            except (ValueError, KeyError):
                pass
    return out


def wordnet_features(anchor_word):
    """
    Returns (pos_label, n_synsets) for the English anchor word.
    pos_label: 'noun', 'verb', 'adj', 'adv', or 'other'
    n_synsets: total number of WordNet synsets (all POS)
    """
    try:
        from nltk.corpus import wordnet as wn

        pos_priority = [
            (wn.NOUN, "noun"),
            (wn.VERB, "verb"),
            (wn.ADJ,  "adj"),
            (wn.ADV,  "adv"),
        ]
        all_synsets = wn.synsets(anchor_word)
        n_synsets = len(all_synsets)

        pos_label = "other"
        for pos_const, label in pos_priority:
            if wn.synsets(anchor_word, pos=pos_const):
                pos_label = label
                break

        return pos_label, n_synsets

    except Exception:
        return "other", 0


def build_rows(model_key):
    meta        = MODELS[model_key]
    words       = load_words()
    d_en        = load_d_en(meta["safe"], meta["peak_layer"])
    freqs       = load_anchor_freq(model_key)
    concreteness = load_concreteness()

    rows = []
    for w in words:
        key = (w["word"], w["lang"])
        if key not in d_en:
            continue

        pos_label, n_synsets = wordnet_features(w["anchor"])
        conc = concreteness.get(w["anchor"].lower(), np.nan)

        rows.append({
            "word":              w["word"],
            "lang":              w["lang"],
            "anchor":            w["anchor"],
            "category":          w["category"],
            "d_en":              d_en[key],
            "anchor_pos":        pos_label,
            "anchor_length":     len(w["anchor"]),
            "anchor_n_synsets":  n_synsets,
            "native_length":     len(w["word"]),
            "anchor_freq":       freqs.get(key, np.nan),
            "anchor_conc":       conc,
            "model":             model_key,
            "layer":             meta["peak_layer"],
        })

    return rows


def analyze(rows, model_key):
    from scipy import stats as scipy_stats

    print(f"\n{'='*60}")
    print(f"Lexical confound analysis — {model_key.upper()} "
          f"(L{MODELS[model_key]['peak_layer']}), n={len(rows)}")

    untr = [r for r in rows if r["category"] == "untranslatable"]
    ctrl = [r for r in rows if r["category"] == "control"]

    # A. Descriptive comparison
    print(f"\n  A. Confound distributions by category:")
    for feat, fmt in [
        ("anchor_length",    ".1f"),
        ("anchor_n_synsets", ".1f"),
        ("native_length",    ".1f"),
        ("anchor_freq",      ".3f"),
        ("anchor_conc",      ".2f"),
    ]:
        u_vals = [r[feat] for r in untr if not np.isnan(r[feat])]
        c_vals = [r[feat] for r in ctrl if not np.isnan(r[feat])]
        if not u_vals or not c_vals:
            continue
        t, p = scipy_stats.ttest_ind(u_vals, c_vals)
        print(f"    {feat:<22} untr={np.mean(u_vals):{fmt}}  "
              f"ctrl={np.mean(c_vals):{fmt}}  p={p:.3f}"
              + ("  ← sig" if p < 0.05 else ""))

    # POS distribution
    from collections import Counter
    u_pos = Counter(r["anchor_pos"] for r in untr)
    c_pos = Counter(r["anchor_pos"] for r in ctrl)
    print(f"\n    anchor_pos (untr): {dict(u_pos)}")
    print(f"    anchor_pos (ctrl): {dict(c_pos)}")

    # B. Spearman correlations with d_en
    print(f"\n  B. Spearman correlations with d_en:")
    for feat in ["anchor_length", "anchor_n_synsets", "native_length",
                 "anchor_freq", "anchor_conc"]:
        all_vals = [r[feat] for r in rows]
        all_d    = [r["d_en"] for r in rows]
        mask     = [not np.isnan(v) for v in all_vals]
        xs = [v for v, m in zip(all_vals, mask) if m]
        ys = [v for v, m in zip(all_d,    mask) if m]
        if len(xs) < 5:
            continue
        r_sp, p_sp = scipy_stats.spearmanr(xs, ys)
        print(f"    {feat:<22} ρ={r_sp:+.3f}  p={p_sp:.4f}"
              + ("  ← sig" if p_sp < 0.05 else ""))

    # C. OLS regression controlling for confounds (cross-language, with language dummies)
    try:
        import statsmodels.formula.api as smf
        import pandas as pd

        df = pd.DataFrame(rows).dropna(subset=["anchor_freq"])
        df["is_untr"] = (df["category"] == "untranslatable").astype(int)

        # Cross-language OLS (note: conflates language-level baseline differences)
        formula = ("d_en ~ is_untr + anchor_length + anchor_n_synsets "
                   "+ native_length + anchor_freq + anchor_conc")
        ols = smf.ols(formula, data=df.dropna(subset=["anchor_conc"])).fit()

        coef = ols.params["is_untr"]
        pval = ols.pvalues["is_untr"]
        conf = ols.conf_int().loc["is_untr"]
        r2   = ols.rsquared

        print(f"\n  C. OLS regression (d_en ~ category + 5 confounds, cross-language):")
        print(f"    NOTE: this analysis conflates language-level baselines.")
        print(f"    See Analysis E for the within-language test (correct for our claim).")
        print(f"    category coef: {coef:+.4f}  "
              f"95% CI [{conf[0]:+.4f}, {conf[1]:+.4f}]  p={pval:.4f}  R²={r2:.3f}")

        # --- SSOT summary capture: concreteness contrast + category coef ---
        cu = [r["anchor_conc"] for r in untr if not np.isnan(r["anchor_conc"])]
        cc = [r["anchor_conc"] for r in ctrl if not np.isnan(r["anchor_conc"])]
        conc_p = (float(scipy_stats.ttest_ind(cu, cc).pvalue)
                  if cu and cc else None)
        SUMMARY[model_key] = {
            "layer": MODELS[model_key]["peak_layer"],
            "cat_coef": float(coef), "cat_p": float(pval),
            "conc_untr": float(np.mean(cu)) if cu else None,
            "conc_ctrl": float(np.mean(cc)) if cc else None,
            "conc_p": conc_p,
        }

        # The beta_cat reported in the paper: language fixed-effects OLS with
        # cluster-robust SEs (clustered by language), covariates length + freq +
        # polysemy (no concreteness, so the full word set with freq is kept).
        try:
            df_fe = df.dropna(subset=["anchor_length", "anchor_freq",
                                      "anchor_n_synsets"])
            fe = smf.ols(
                "d_en ~ is_untr + anchor_length + anchor_freq "
                "+ anchor_n_synsets + C(lang)", data=df_fe
            ).fit(cov_type="cluster", cov_kwds={"groups": df_fe["lang"]})
            SUMMARY[model_key]["cat_coef_fe"] = float(fe.params["is_untr"])
            SUMMARY[model_key]["cat_p_fe"] = float(fe.pvalues["is_untr"])
            SUMMARY[model_key]["cat_fe_n"] = int(fe.nobs)
            print(f"\n  C2. Language-FE OLS + cluster-robust SE "
                  f"(len+freq+poly): beta={fe.params['is_untr']:+.4f} "
                  f"p={fe.pvalues['is_untr']:.4f}  n={int(fe.nobs)}")
        except Exception as e:
            print(f"  [C2 language-FE regression failed: {e}]")

        print(f"\n    Confound coefficients:")
        for var in ["anchor_length", "anchor_n_synsets", "native_length",
                    "anchor_freq", "anchor_conc"]:
            if var in ols.params:
                c = ols.params[var]; p = ols.pvalues[var]
                print(f"      {var:<22} {c:+.4f}  p={p:.4f}"
                      + ("  ← sig" if p < 0.05 else ""))

        # D. Mixed-effects LMM with language random intercept
        try:
            me_formula = ("d_en ~ is_untr + anchor_length + anchor_n_synsets "
                          "+ native_length + anchor_freq + anchor_conc")
            df_me = df.dropna(subset=["anchor_conc"])
            me_model = smf.mixedlm(me_formula, data=df_me, groups=df_me["lang"])
            me_fit   = me_model.fit(reml=True, method="lbfgs")

            me_coef = me_fit.params["is_untr"]
            me_p    = me_fit.pvalues["is_untr"]
            print(f"\n  D. LMM (+ language random intercept, 5 confounds):")
            print(f"    category coef: {me_coef:+.4f}  p={me_p:.4f}")
            if me_p < 0.05:
                print("    → Category effect survives LMM with language random effects.")
            else:
                print("    → Category effect not significant in LMM (p≥0.05).")
                print("      Language-level variance absorbs the cross-language signal.")
        except Exception as e:
            print(f"\n  D. LMM: {e}")

        # E. WITHIN-LANGUAGE REGRESSION (correct test for our claim)
        # For each language: compute per-group mean confounds and Δ_L.
        # Regress Δ_L against confound differences within each language.
        print(f"\n  E. Within-language regression (correct test for Δ_L < 0):")
        print(f"    For each language: Δ_L ~ diff(confound) within language.")

        lang_rows = []
        for lang in df["lang"].unique():
            sub = df[df["lang"] == lang]
            u = sub[sub["is_untr"] == 1]
            c = sub[sub["is_untr"] == 0]
            if len(u) < 2 or len(c) < 2:
                continue
            delta_L = u["d_en"].mean() - c["d_en"].mean()
            lang_rows.append({
                "lang":      lang,
                "delta_L":   delta_L,
                "diff_len":  u["anchor_length"].mean()    - c["anchor_length"].mean(),
                "diff_syn":  u["anchor_n_synsets"].mean() - c["anchor_n_synsets"].mean(),
                "diff_nat":  u["native_length"].mean()    - c["native_length"].mean(),
                "diff_freq": u["anchor_freq"].mean()      - c["anchor_freq"].mean(),
                "diff_conc": u["anchor_conc"].dropna().mean() - c["anchor_conc"].dropna().mean()
                             if not u["anchor_conc"].dropna().empty else np.nan,
                "n_untr":    len(u),
                "n_ctrl":    len(c),
            })

        if len(lang_rows) >= 5:
            df_lang = pd.DataFrame(lang_rows).dropna()
            print(f"    n_languages={len(df_lang)}")

            # Show what confound differences exist within languages
            for col in ["diff_len", "diff_syn", "diff_nat", "diff_freq", "diff_conc"]:
                vals = df_lang[col].values
                feat = col.replace("diff_", "")
                rsp, psp = scipy_stats.spearmanr(vals, df_lang["delta_L"].values)
                print(f"    {feat:<12}  within-lang diff mean={np.mean(vals):+.2f}  "
                      f"ρ(vs Δ_L)={rsp:+.3f}  p={psp:.3f}"
                      + ("  ← sig" if psp < 0.05 else ""))

            # OLS within-language
            try:
                wl_formula = "delta_L ~ diff_len + diff_syn + diff_nat + diff_freq + diff_conc"
                wl_ols = smf.ols(wl_formula, data=df_lang).fit()
                intercept = wl_ols.params["Intercept"]
                int_p     = wl_ols.pvalues["Intercept"]
                print(f"\n    Within-language OLS intercept (= mean Δ_L when all confound "
                      f"diffs=0):")
                print(f"      intercept={intercept:+.4f}  p={int_p:.4f}  R²={wl_ols.rsquared:.3f}")
                if int_p < 0.05 and intercept < 0:
                    print("      → Significant negative intercept: Δ_L < 0 even when "
                          "confound differences are zero.")
                    print("        Category effect is not explained by lexical confounds.")
                elif int_p >= 0.05:
                    print("      → Intercept not significant — Δ_L driven by confound diffs.")
            except Exception as e:
                print(f"    Within-language OLS failed: {e}")
        else:
            print(f"    Too few languages ({len(lang_rows)}) for within-language regression.")

    except ImportError:
        print("\n  C/D/E: statsmodels not available.")

    return rows


def save_csv(all_rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "lexical_confounds.csv")
    fieldnames = ["word", "lang", "anchor", "category", "model", "layer",
                  "d_en", "anchor_pos", "anchor_length", "anchor_n_synsets",
                  "native_length", "anchor_freq", "anchor_conc"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nSaved {path}")


def save_plot(all_rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    import pandas as pd
    df = pd.DataFrame(all_rows)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    colors = {"untranslatable": "crimson", "control": "steelblue"}
    feats  = ["anchor_length", "anchor_n_synsets", "native_length", "anchor_freq"]
    feat_labels = ["Anchor length (chars)", "Anchor polysemy (synsets)",
                   "Native word length", "Anchor Zipf frequency"]

    # Top row: confound distributions
    for i, (feat, flabel) in enumerate(zip(feats[:3], feat_labels[:3])):
        ax = axes[0][i]
        for cat in ("untranslatable", "control"):
            vals = df[df["category"] == cat][feat].dropna()
            ax.hist(vals, bins=15, alpha=0.6, color=colors[cat],
                    label=f"{cat} (μ={vals.mean():.1f})", density=True)
        ax.set_xlabel(flabel)
        ax.set_ylabel("Density")
        ax.set_title(f"Confound: {flabel}")
        ax.legend(fontsize=7)

    # Top-right: anchor_freq
    ax = axes[0][2]
    for cat in ("untranslatable", "control"):
        vals = df[df["category"] == cat]["anchor_freq"].dropna()
        ax.hist(vals, bins=15, alpha=0.6, color=colors[cat],
                label=f"{cat} (μ={vals.mean():.2f})", density=True)
    ax.set_xlabel(feat_labels[3])
    ax.set_ylabel("Density")
    ax.set_title("Confound: Anchor Zipf frequency\n(higher = more common)")
    ax.legend(fontsize=7)

    # Bottom row: d_en vs. each confound with category color
    for i, (feat, flabel) in enumerate(zip(feats[:3], feat_labels[:3])):
        ax = axes[1][i]
        for cat in ("untranslatable", "control"):
            sub = df[df["category"] == cat].dropna(subset=[feat])
            ax.scatter(sub[feat], sub["d_en"], color=colors[cat],
                       alpha=0.4, s=20, label=cat if i == 0 else "")
        ax.set_xlabel(flabel)
        ax.set_ylabel("d_en (mBERT peak layer)")
        ax.set_title(f"d_en vs. {flabel}")

    # Bottom-right: POS bar chart
    ax = axes[1][2]
    pos_cats = ["noun", "verb", "adj", "adv", "other"]
    for j, cat in enumerate(("untranslatable", "control")):
        sub = df[(df["category"] == cat) & (df["model"] == "mbert")]
        counts = [sum(sub["anchor_pos"] == p) for p in pos_cats]
        x = np.arange(len(pos_cats))
        ax.bar(x + j * 0.35 - 0.175, counts, 0.35,
               color=colors[cat], alpha=0.8, label=cat)
    ax.set_xticks(np.arange(len(pos_cats)))
    ax.set_xticklabels(pos_cats, fontsize=9)
    ax.set_ylabel("Count")
    ax.set_title("Anchor POS distribution by category")
    ax.legend(fontsize=8)

    fig.suptitle("Lexical Confound Controls for Δ_L\n"
                 "(do category differences in length/polysemy/frequency explain the effect?)",
                 fontsize=11)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "lexical_confounds.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)


def main():
    # Download WordNet if needed
    import nltk
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

    all_rows = []
    for model_key in MODELS:
        print(f"\nBuilding features for {model_key} ...")
        rows = build_rows(model_key)
        analyzed = analyze(rows, model_key)
        all_rows.extend(analyzed)

    save_csv(all_rows)
    save_plot(all_rows)
    if SUMMARY:
        import json
        spath = os.path.join(RESULTS_DIR, "lexical_confounds_summary.json")
        with open(spath, "w") as fh:
            json.dump(SUMMARY, fh, indent=2)
        print(f"Saved {spath}")
    print("\nLexical confound analysis complete.")
    print("Concreteness: Brysbaert et al. (2014) norms loaded from "
          "data/concreteness_brysbaert.csv (39,954 English words).")


if __name__ == "__main__":
    main()
