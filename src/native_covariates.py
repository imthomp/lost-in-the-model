"""
Native-word rarity / fragmentation check for the corrected (span-fixed) d_en result.

Open confound (HANDOFF "If the project resumes"): untranslatables sit farther from their
English glosses than exact translations (controls), but caliper matching balances only the
ENGLISH anchors. Untranslatable native words may be rarer or split into more subword tokens,
and either could push them away from English on its own.

Design (fixed before looking at the output, 2026-12-16):
  - Words: category untranslatable vs control only.
  - Outcome: per-word d_en averaged over the middle third of the model's layers
    (layers L/3 .. 2L/3, inclusive, 1-indexed), from results/d_en_{model}.csv
    and, separately, the language-mean-centered results/d_en_centered_{model}.csv.
  - Covariates:
      n_tok  = mean number of the model's tokens overlapping the word's span
               (data/target_spans.csv, same matcher as extraction), over its sentences;
      zipf   = wordfreq Zipf frequency of the native word in its language
               (only languages wordfreq covers; others are dropped from the zipf models;
               ja/ko also dropped because wordfreq needs MeCab, absent from this env).
  - Models (OLS, cluster-robust SEs by language, language fixed effects):
      M0: d ~ untr + C(lang)                          (all words)
      M1: d ~ untr + n_tok + C(lang)                  (all words)
      M2: d ~ untr + C(lang)                          (wordfreq-covered words)
      M3: d ~ untr + n_tok + zipf + C(lang)           (wordfreq-covered words)
    Report the untr coefficient, its 95% CI and p in each.
  - Reading rule: if the untr coefficient keeps its sign and stays significant in M1 and M3,
    measured rarity/fragmentation does not explain the gap. That does NOT rule out rarity
    effects the covariates miss; the rare-but-translatable word control is still the
    decisive test. If it shrinks to non-significance, rarity/fragmentation is a live
    explanation.

CPU only (tokenizers + wordfreq). Writes results/native_covariates.csv and prints a table.

Usage:
    .venv/bin/python src/native_covariates.py
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from transformers import AutoTokenizer
from wordfreq import available_languages, zipf_frequency

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from target_tokens import encode_with_target, load_spans

MODELS = {
    "bert-base-multilingual-cased": "bert-base-multilingual-cased",
    "xlm-roberta-large": "xlm-roberta-large",
    "meta-llama_Llama-3.1-8B": "meta-llama/Llama-3.1-8B",
    "meta-llama_Meta-Llama-3-70B": "meta-llama/Meta-Llama-3-70B",
    "CohereForAI_aya-expanse-8b": "CohereForAI/aya-expanse-8b",
    "google_gemma-7b": "google/gemma-7b",
    "mistralai_Mistral-7B-v0.1": "mistralai/Mistral-7B-v0.1",
}
WF_LANG = {"no": "nb", "tl": "fil"}  # dataset code -> wordfreq code
CATS = ("untranslatable", "control")


def load_sentences():
    out = defaultdict(list)
    with open(os.path.join(ROOT, "data", "sentences.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(r["word"], r["lang"])].append((r["sent_idx"], r["sentence"]))
    return out


def zipf(word, lang):
    code = WF_LANG.get(lang, lang)
    if code not in available_languages():
        return np.nan
    try:
        return zipf_frequency(word, code)
    except ImportError:  # ja/ko need MeCab, not installed in this env: dropped from zipf models
        return np.nan


def token_counts(tok, sentences, spans):
    out = {}
    for (word, lang), sents in sentences.items():
        ns = []
        for idx, s in sents:
            key = ("sentences", word, lang, str(idx))
            if key in spans:
                _, ids = encode_with_target(tok, s, spans[key])
                ns.append(len(ids))
        out[(word, lang)] = float(np.mean(ns)) if ns else np.nan
    return out


def mid_mean(path):
    d = pd.read_csv(path)
    d = d[d.category.isin(CATS)]
    L = d.layer.max()
    lo, hi = int(np.ceil(L / 3)), int(np.floor(2 * L / 3))
    d = d[(d.layer >= lo) & (d.layer <= hi)]
    return d.groupby(["word", "lang", "category"], as_index=False).d_en.mean(), (lo, hi)


def fit(df, formula):
    m = smf.ols(formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["lang"]})
    lo, hi = m.conf_int().loc["untr"]
    return m.params["untr"], lo, hi, m.pvalues["untr"], int(m.nobs)


def main():
    spans = load_spans()
    sentences = load_sentences()
    rows = []
    for safe, hf in MODELS.items():
        tok = AutoTokenizer.from_pretrained(hf)
        ntok = token_counts(tok, sentences, spans)
        for variant, fname in (("raw", f"d_en_{safe}.csv"), ("centered", f"d_en_centered_{safe}.csv")):
            path = os.path.join(ROOT, "results", fname)
            if not os.path.exists(path):
                continue
            d, (lo, hi) = mid_mean(path)
            d["untr"] = (d.category == "untranslatable").astype(int)
            d["n_tok"] = [ntok.get((w, l), np.nan) for w, l in zip(d.word, d.lang)]
            d["zipf"] = [zipf(w, l) for w, l in zip(d.word, d.lang)]
            d = d.dropna(subset=["n_tok"])
            dz = d.dropna(subset=["zipf"])
            specs = [
                ("M0", d, "d_en ~ untr + C(lang)"),
                ("M1", d, "d_en ~ untr + n_tok + C(lang)"),
                ("M2", dz, "d_en ~ untr + C(lang)"),
                ("M3", dz, "d_en ~ untr + n_tok + zipf + C(lang)"),
            ]
            desc = {
                "ntok_untr": d[d.untr == 1].n_tok.mean(), "ntok_ctrl": d[d.untr == 0].n_tok.mean(),
                "zipf_untr": dz[dz.untr == 1].zipf.mean(), "zipf_ctrl": dz[dz.untr == 0].zipf.mean(),
            }
            for name, df, f in specs:
                b, cl, ch, p, n = fit(df, f)
                rows.append(dict(model=safe, variant=variant, layers=f"{lo}-{hi}", spec=name,
                                 coef_untr=b, ci_lo=cl, ci_hi=ch, p=p, n=n, **desc))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "results", "native_covariates.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
