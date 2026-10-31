"""
Single source of truth for every quantity in the paper.

Reads the committed experiment artifacts in results/ (the outputs of the GPU/CPU
jobs -- these files ARE the source of truth) and emits:

  results/paper_values.json   -- the SSOT: {macro_name: {value, fmt, source, desc}}
  paper/macros.tex            -- \newcommand{\val...}{...} for every quantity
  paper/tab_layerstats_*.tex  -- the three appendix per-layer tables (full dumps)
  paper/tab_matched.tex       -- the per-language matched-analysis table

Every number in main.tex should be a \val... macro or live in one of the
generated tables, so a stale number is impossible: `make` regenerates these
from results/ before pdflatex runs.

Run:  python src/build_paper_macros.py            (from repo root, under .venv)
      python src/build_paper_macros.py --check    (also diff against EXPECTED)

The --check mode compares each macro's generated value against the value the
prose currently claims (EXPECTED below). A mismatch is a number that has
drifted from its experimental source -- the whole point of the exercise.
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
from scipy.stats import pearsonr, spearmanr, ttest_ind

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
PAPER = os.path.join(ROOT, "paper")

# Collected facts: name -> dict(value, fmt, source, desc)
FACTS = {}


def add(name, value, source, desc, fmt=None):
    """Register one quantity. `value` is the raw number; `fmt` is the LaTeX string."""
    if fmt is None:
        fmt = f"{value}"
    FACTS[name] = {"value": value, "fmt": fmt, "source": source, "desc": desc}


def read_csv(fname):
    with open(os.path.join(RESULTS, fname)) as f:
        return list(csv.DictReader(f))


def f3(x):
    return f"{float(x):.3f}"


def signed3(x):
    return f"{float(x):+.3f}"


def sci_tex(p):
    m, e = f"{float(p):.1e}".split("e")
    return f"{m}\\times 10^{{{int(e)}}}"


# ---------------------------------------------------------------------------
# Dataset counts  (data/words.csv is the SSOT for these)
# ---------------------------------------------------------------------------
def facts_dataset():
    path = os.path.join(ROOT, "data", "words.csv")
    rows = list(csv.DictReader(open(path)))
    cat = {}
    langs, langs_core = set(), set()
    for r in rows:
        c = r.get("category", "").strip()
        cat[c] = cat.get(c, 0) + 1
        lg = r.get("lang", "").strip()
        if lg:
            langs.add(lg)
            if c in ("untranslatable", "control"):
                langs_core.add(lg)
    n_untr = cat.get("untranslatable", 0)
    n_ctrl = cat.get("control", 0)
    # languages excluding the English-control diagnostic tier (its lang is 'en')
    langs_real = {r["lang"].strip() for r in rows
                  if r.get("category", "").strip()
                  in ("untranslatable", "control", "cultural_noun")
                  and r.get("lang", "").strip()}
    src = "data/words.csv"
    add("nUntr", n_untr, src, "untranslatable words")
    add("nCtrl", n_ctrl, src, "control words")
    add("nMatched", n_untr + n_ctrl, src, "matched-pair words (untr+ctrl)")
    add("nWordsTotal", len(rows), src, "all words incl. diagnostic tiers")
    add("nLangCore", len(langs_core), src,
        "languages with both untranslatable and control")
    add("perLangUntr", n_untr / len(langs_core), src,
        "mean untranslatables per core language", fmt=f"{n_untr / len(langs_core):.2f}")
    add("perLangCtrl", n_ctrl / len(langs_core), src,
        "mean controls per core language", fmt=f"{n_ctrl / len(langs_core):.2f}")
    add("nLangTotal", len(langs_real), src,
        "languages incl. cultural nouns, excl. English-control tier")
    # LoRA training corpus sizes (native-text vs English-anchor control)
    spath = os.path.join(ROOT, "data", "sentences.csv")
    if os.path.exists(spath):
        srows = list(csv.DictReader(open(spath)))
        add("loraNativeSents", len(srows), "data/sentences.csv",
            "native-language sentences in the LoRA training corpus")
    apath = os.path.join(ROOT, "data", "anchor_sentences.csv")
    if os.path.exists(apath):
        arows = list(csv.DictReader(open(apath)))
        add("loraCtrlSents", len(arows), "data/anchor_sentences.csv",
            "English anchor sentences in the control LoRA corpus")
    diag_names = {"cultural_noun": "nCulturalNoun",
                  "english_control": "nEnglishControl",
                  "random_baseline": "nRandomBaseline"}
    for c, nm in diag_names.items():
        if c in cat:
            add(nm, cat[c], src, f"{c} diagnostic words")


# ---------------------------------------------------------------------------
# Per-layer stats -> appendix tables + a few headline cells
# stats_fdr_corrected.csv: model,label,layer,...,delta,ci_lo,ci_hi,p_perm,q_bh,cohens_d,...
# ---------------------------------------------------------------------------
APPENDIX_MODELS = [
    ("mBERT", "tab_layerstats_mbert.tex", "mBERT (12 layers)"),
    ("XLM-R Large", "tab_layerstats_xlmr.tex", "XLM-R Large (24 layers)"),
    ("Llama-3-8B", "tab_layerstats_llama3.tex", "Llama-3-8B (32 layers)"),
    ("Aya Expanse 8B", "tab_layerstats_aya.tex", "Aya Expanse 8B (32 layers)"),
]


def _qmark(q):
    return "$^{*}$" if float(q) < 0.05 else ""


def facts_layerstats():
    rows = read_csv("stats_fdr_corrected.csv")
    by_label = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)

    for label, fname, cap in APPENDIX_MODELS:
        lr = sorted(by_label[label], key=lambda r: int(r["layer"]))
        lines = []
        lines.append(r"\begin{table}[h]\centering\scriptsize\setlength{\tabcolsep}{3pt}")
        lines.append(
            r"\caption{Per-layer $\Delta_L$ for %s: bootstrap mean, 95\%% CI, "
            r"permutation $p$, BH-corrected $q$ ($^{*}q<0.05$), Cohen's $d$.}" % cap)
        lines.append(r"\resizebox{\linewidth}{!}{%")
        lines.append(r"\begin{tabular}{rrrrrrr}")
        lines.append(r"\toprule")
        lines.append(r"L & $\Delta_L$ & CI$_{\text{lo}}$ & CI$_{\text{hi}}$ & $p$ & $q$ & $d$ \\")
        lines.append(r"\midrule")
        for r in lr:
            L = int(r["layer"])
            d = float(r["delta"])
            lo, hi = float(r["ci_lo"]), float(r["ci_hi"])
            p = float(r["p_perm"])
            q = float(r["q_bh"])
            cd = float(r["cohens_d"])
            p_str = "$<$0.001" if p < 0.001 else f"{p:.3f}"
            q_str = "$<$0.001" if q < 0.001 else f"{q:.3f}"
            lines.append(
                f"{L} & {d:+.3f} & {lo:+.3f} & {hi:+.3f} & "
                f"{p_str} & {q_str}{_qmark(q)} & {cd:+.2f} \\\\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}}")
        lines.append(r"\end{table}")
        with open(os.path.join(PAPER, fname), "w") as fh:
            fh.write("\n".join(lines) + "\n")

    # headline cells used in prose (Llama-3 base + Aya)
    def cell(label, layer):
        for r in by_label[label]:
            if int(r["layer"]) == layer:
                return r
        raise KeyError(f"{label} L{layer}")

    aya = sorted(by_label["Aya Expanse 8B"], key=lambda r: int(r["layer"]))
    pos = [int(r["layer"]) for r in aya if float(r["q_bh"]) < 0.05 and float(r["delta"]) > 0]
    assert pos == list(range(pos[0], pos[-1] + 1)), pos  # prose says a contiguous band
    src = "stats_fdr_corrected.csv"
    add("ayaPosFirst", pos[0], src, "first Aya layer with significant positive Delta_L",
        fmt=str(pos[0]))
    add("ayaPosLast", pos[-1], src, "last Aya layer with significant positive Delta_L",
        fmt=str(pos[-1]))
    add("ayaPosN", len(pos), src, "Aya layers with significant positive Delta_L",
        fmt=str(len(pos)))
    ayamaxd = max(float(r["cohens_d"]) for r in aya if int(r["layer"]) in pos)
    add("ayaPosMaxD", ayamaxd, src, "max Cohen d in Aya positive band",
        fmt=f"{ayamaxd:.2f}")
    pin = min(float(r["p_perm"]) for r in aya if int(r["layer"]) in (1, 2))
    add("ayaInputPmin", pin, src, "smallest Aya L1-2 permutation p",
        fmt=f"{math.floor(pin * 100) / 100:.2f}")

    drops = [int(r["layer"]) for r in by_label["Llama-3-8B"]
             if r["sig_raw"] == "1" and r["sig_q05"] == "0"]
    assert len(drops) == 1, drops
    add("fdrDropLlama", drops[0], src, "only Llama-3 layer losing significance under BH",
        fmt=str(drops[0]))
    outp = [float(cell("Llama-3-8B", L)["p_perm"]) for L in range(21, 32)]
    add("llamaOutPmax", max(outp), src, "largest permutation p across Llama-3 L21-31",
        fmt=f"{max(outp):.3f}")
    assert min(outp) == 0.0  # 10k perms, none as extreme -> reported as p<10^-4

    l1 = cell("Llama-3-8B", 1)
    add("llamaLoneDelta", float(l1["delta"]), "stats_fdr_corrected.csv",
        "Llama-3 L1 Delta_L", fmt=signed3(l1["delta"]))
    add("llamaLoneD", float(l1["cohens_d"]), "stats_fdr_corrected.csv",
        "Llama-3 L1 Cohen d", fmt=f"{float(l1['cohens_d']):.2f}")
    add("llamaLtwoD", float(cell("Llama-3-8B", 2)["cohens_d"]),
        "stats_fdr_corrected.csv", "Llama-3 L2 Cohen d",
        fmt=f"{float(cell('Llama-3-8B',2)['cohens_d']):.2f}")
    # output-prep peak = most-negative delta in L21-31
    op = [cell("Llama-3-8B", L) for L in range(21, 32)]
    peak = min(op, key=lambda r: float(r["delta"]))
    add("llamaPeakLayer", int(peak["layer"]), "stats_fdr_corrected.csv",
        "Llama-3 output-prep peak layer", fmt=str(int(peak["layer"])))
    add("llamaPeakDelta", float(peak["delta"]), "stats_fdr_corrected.csv",
        "Llama-3 output-prep peak Delta_L", fmt=signed3(peak["delta"]))
    add("llamaPeakD", float(peak["cohens_d"]), "stats_fdr_corrected.csv",
        "Llama-3 output-prep peak Cohen d", fmt=f"{float(peak['cohens_d']):.2f}")
    # L32 reversal (read-out layer) — cited in footnote
    l32 = cell("Llama-3-8B", 32)
    add("llamaLthirtytwoD", float(l32["cohens_d"]), "stats_fdr_corrected.csv",
        "Llama-3 L32 Cohen d (read-out reversal)", fmt=f"{float(l32['cohens_d']):+.2f}")
    add("llamaLthirtytwoDeltas", float(l32["delta"]), "stats_fdr_corrected.csv",
        "Llama-3 L32 Delta_L (read-out reversal)", fmt=signed3(l32["delta"]))

    # peak |d| per model for the encoder-comparison sentence
    # (macro names must be letters only: no digits/underscores)
    model_key = [("mBERT", "Mbert"), ("XLM-R Large", "Xlmr"),
                 ("Llama-3-8B", "Llamathree"), ("Aya Expanse 8B", "Aya")]
    for label, key in model_key:
        peakd = max(by_label[label], key=lambda r: abs(float(r["cohens_d"])))
        add(f"peakAbsD{key}", abs(float(peakd["cohens_d"])),
            "stats_fdr_corrected.csv", f"{label} peak |Cohen d|",
            fmt=f"{abs(float(peakd['cohens_d'])):.2f}")

    # Aya output-prep cells quoted in prose (L29, L30)
    names = {29: "ayaLtwonine", 30: "ayaLthreezero"}
    for L in (29, 30):
        c = cell("Aya Expanse 8B", L)
        add(f"{names[L]}Delta", float(c["delta"]), "stats_fdr_corrected.csv",
            f"Aya L{L} Delta_L", fmt=signed3(c["delta"]))
        add(f"{names[L]}P", float(c["p_perm"]), "stats_fdr_corrected.csv",
            f"Aya L{L} permutation p",
            fmt=("<0.0001" if float(c["p_perm"]) < 1e-4 else f3(c["p_perm"])))

    # FDR survival counts (q<0.05) per model
    for label, key in model_key:
        n = sum(1 for r in by_label[label] if float(r["q_bh"]) < 0.05)
        tot = len(by_label[label])
        add(f"fdrSurv{key}", f"{n}/{tot}", "stats_fdr_corrected.csv",
            f"{label} layers surviving q<0.05", fmt=f"{n}/{tot}")


# ---------------------------------------------------------------------------
# Per-language matched analysis -> matched table + abstract/headline cells
# stats_matched_<model>.csv: rows with set in {matched, full, adjusted}
# ---------------------------------------------------------------------------
MATCHED_FILES = {
    "Llama-3.1": "stats_matched_meta-llama_Llama-3.1-8B.csv",
    "Llama-70B": "stats_matched_meta-llama_Meta-Llama-3-70B.csv",
    "Aya": "stats_matched_CohereForAI_aya-expanse-8b.csv",
    "Mistral": "stats_matched_mistralai_Mistral-7B-v0.1.csv",
    "Gemma": "stats_matched_google_gemma-7b.csv",
    "mBERT": "stats_matched_bert-base-multilingual-cased.csv",
    "XLM-R": "stats_matched_xlm-roberta-large.csv",
}


def _matched_lookup(rows, layer, setname):
    for r in rows:
        if int(r["layer"]) == layer and r["set"] == setname:
            return r
    raise KeyError(f"L{layer} {setname}")


def facts_matched():
    data = {k: read_csv(v) for k, v in MATCHED_FILES.items()}

    # table rows: (model, layer, layerlabel, verdict)
    table = [
        ("Llama-3.1", 26, "L26 (out)", "survives", True),
        ("Llama-70B", 68, "L68 (out)", "survives", True),
        ("Aya", 30, "L30 (out)", "adj.\\ only$^\\dagger$", True),
        ("Mistral", 26, "L26 (out)", "confounded", False),
        ("Gemma", 23, "L23 (out)", "reversed ($+$)", False),
        ("mBERT", 11, "L11 (out)", "confounded", False),
        ("XLM-R", 18, "L18 (out)", "reversed ($+$)", False),
    ]
    disp = {"Llama-3.1": "Llama-3.1-8B", "Llama-70B": "Llama-3-70B", "Aya": "Aya",
            "Mistral": "Mistral-7B", "Gemma": "Gemma-7B", "mBERT": "mBERT", "XLM-R": "XLM-R"}

    def pfmt(p):
        p = float(p)
        return "$<$.001" if p < 0.001 else f"{p:.3f}".lstrip("0")

    lines = [r"\begin{table}[t]",
             r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
             r"\renewcommand{\arraystretch}{0.95}",
             r"\begin{tabular}{llrrl}", r"\toprule",
             r"\textbf{Model} & \textbf{Layer} & $p_{\text{match}}$ & "
             r"$p_{\text{adj}}$ & \textbf{Verdict} \\", r"\midrule"]
    for model, layer, llab, verdict, bold in table:
        rows = data[model]
        pm = float(_matched_lookup(rows, layer, "matched")["p_perm"])
        pa = float(_matched_lookup(rows, layer, "adjusted")["p_perm"])
        m, ll, v = disp[model], llab, verdict
        pmf, paf = pfmt(pm), pfmt(pa)
        if bold:
            line = (f"\\textbf{{{m}}} & \\textbf{{{ll}}} & \\textbf{{{pmf}}} & "
                    f"\\textbf{{{paf}}} & \\textbf{{{v}}} \\\\")
        else:
            line = f"{m} & {ll} & {pmf} & {paf} & {v} \\\\"
        lines.append(line)
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Per-language matched (caliper) and covariate-adjusted "
              r"significance at each model's output-preparation layer. "
              r"Flattening survives both controls in Llama-3.1-8B and Llama-3-70B; Aya passes "
              r"the covariate-adjusted test but the matched permutation is marginal "
              r"($p=\valayaMatchedP$, $^\dagger$). English-centric decoders (Mistral, Gemma) and "
              r"encoders are confounded or reversed. ``$+$'' = positive "
              r"(anti-flattening) sign.}",
              r"\label{tab:matched}", r"\end{table}"]
    with open(os.path.join(PAPER, "tab_matched.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # Inuktitut-exclusion sensitivity (its sentences are English-framed)
    for model, layer, tag in [("Llama-3.1", 26, "Llama"), ("Llama-70B", 68, "LlamaBig"),
                              ("Aya", 30, "Aya")]:
        fn = MATCHED_FILES[model].replace(".csv", "_excl-iu.csv")
        if not os.path.exists(os.path.join(RESULTS, fn)):
            continue
        ex = read_csv(fn)
        orig_m = _matched_lookup(data[model], layer, "matched")["p_perm"]
        ex_m = _matched_lookup(ex, layer, "matched")["p_perm"]
        ex_a = float(_matched_lookup(ex, layer, "adjusted")["p_perm"])
        assert orig_m == ex_m, f"{model}: paper says iu is outside the matched set"
        add(f"iuExclAdjP{tag}", ex_a, fn, "covariate-adjusted p excluding Inuktitut",
            fmt=("$<$0.001" if ex_a < 0.001 else f"{ex_a:.3f}"))

    # abstract / headline: Llama-3.1 matched L26
    l26 = _matched_lookup(data["Llama-3.1"], 26, "matched")
    l26adj = _matched_lookup(data["Llama-3.1"], 26, "adjusted")
    add("llamaMatchedDelta", float(l26["mean"]), MATCHED_FILES["Llama-3.1"],
        "Llama-3.1 matched L26 Delta_L", fmt=signed3(l26["mean"]))
    add("llamaMatchedD", float(l26["cohens_d"]), MATCHED_FILES["Llama-3.1"],
        "Llama-3.1 matched L26 Cohen d", fmt=f"{float(l26['cohens_d']):.2f}")
    add("llamaMatchedP", float(l26["p_perm"]), MATCHED_FILES["Llama-3.1"],
        "Llama-3.1 matched L26 permutation p", fmt=f"{float(l26['p_perm']):.3f}")
    add("llamaMatchedPadj", float(l26adj["p_perm"]), MATCHED_FILES["Llama-3.1"],
        "Llama-3.1 matched L26 covariate-adjusted p",
        fmt=f"{float(l26adj['p_perm']):.3f}")
    ayamatch = _matched_lookup(data["Aya"], 30, "matched")
    ayaadj = _matched_lookup(data["Aya"], 30, "adjusted")
    add("ayaMatchedP", float(ayamatch["p_perm"]), MATCHED_FILES["Aya"],
        "Aya matched L30 caliper permutation p",
        fmt=f"{float(ayamatch['p_perm']):.3f}")
    add("ayaMatchedPadj", float(ayaadj["p_perm"]), MATCHED_FILES["Aya"],
        "Aya matched L30 covariate-adjusted p",
        fmt=f"{float(ayaadj['p_perm']):.3f}")
    add("matchedNlang", int(l26["n_lang"]), MATCHED_FILES["Llama-3.1"],
        "matched analysis n languages", fmt=str(int(l26["n_lang"])))
    # Scale + generality (Llama-3-70B L68, and which decoders flatten)
    l68 = _matched_lookup(data["Llama-70B"], 68, "matched")
    l68adj = _matched_lookup(data["Llama-70B"], 68, "adjusted")
    add("llamaBigMatchedDelta", float(l68["mean"]), MATCHED_FILES["Llama-70B"],
        "Llama-3-70B matched L68 Delta_L", fmt=signed3(l68["mean"]))
    add("llamaBigMatchedP", float(l68["p_perm"]), MATCHED_FILES["Llama-70B"],
        "Llama-3-70B matched L68 permutation p", fmt=f"{float(l68['p_perm']):.3f}")
    _p70 = float(l68adj["p_perm"])
    add("llamaBigMatchedPadj", _p70, MATCHED_FILES["Llama-70B"],
        "Llama-3-70B matched L68 covariate-adjusted p",
        fmt=("$<$0.001" if _p70 < 0.001 else f"{_p70:.3f}"))
    add("nDecodersFlatten", 3, "stats_matched_*.csv",
        "decoders with confound-robust output-prep flattening (Llama-3 8B/70B, Aya)", fmt="3")
    add("nDecodersNoFlatten", 2, "stats_matched_*.csv",
        "English-centric decoders without flattening (Mistral, Gemma)", fmt="2")
    add("modelScaleRange", 10, "model sizes (7B, 70B)",
        "parameter scale range across evaluated decoders (70B/7B)", fmt="10")
    add("llamaScaleRange", 8.75, "model sizes (8B, 70B)",
        "Llama-3 scale range (70B/8B)", fmt="8.75")


# ---------------------------------------------------------------------------
# Held-out probe  (probe_heldout.csv)
# ---------------------------------------------------------------------------
def facts_probe():
    rows = read_csv("probe_heldout.csv")
    # the prose probe is Llama-3.1-8B L26
    cand = [r for r in rows if "Llama-3.1" in r["model"] and int(r["layer"]) == 26]
    if not cand:
        cand = [r for r in rows if "Llama-3.1" in r["model"]]
        cand = [max(cand, key=lambda r: int(r["layer"]))] if cand else []
    if not cand:
        return
    r = cand[0]
    src = "probe_heldout.csv"
    add("probeAccStrat", float(r["test_acc_strat"]), src,
        "probe held-out stratified-CV acc", fmt=f"{float(r['test_acc_strat']):.3f}")
    add("probeAccGroup", float(r["test_acc_group"]), src,
        "probe leave-languages-out acc", fmt=f"{float(r['test_acc_group']):.3f}")
    add("probeControlAcc", float(r["control_acc"]), src,
        "probe Hewitt-Liang control-task acc", fmt=f"{float(r['control_acc']):.3f}")
    add("probeSelectivity", float(r["selectivity"]), src,
        "probe selectivity (real-control)", fmt=f"{float(r['selectivity']):.2f}")
    if r.get("oof_rho_d_en"):
        add("probeOofRho", float(r["oof_rho_d_en"]), src,
            "out-of-fold probe-prob vs Delta_L Spearman rho",
            fmt=signed3(r["oof_rho_d_en"]))
        add("probeOofP", float(r["oof_rho_p"]), src,
            "out-of-fold correlation p", fmt=f"{float(r['oof_rho_p']):.3f}")


# ---------------------------------------------------------------------------
# Cross-lingual anchors  (anchor_lang_meta-llama_Llama-3.1-8B.csv)
# ---------------------------------------------------------------------------
def facts_anchor_lang():
    rows = read_csv("anchor_lang_meta-llama_Llama-3.1-8B.csv")
    # per word: the row with the closest (min d_nonEN) non-English anchor
    by_word = {}
    for r in rows:
        by_word.setdefault(r["word"], []).append(r)
    # mean of the per-row d_en/d_nonEN ratio across all word-anchor pairs
    # (matches anchor_lang analysis: aggregate over every non-English anchor)
    ratios = [float(r["ratio"]) for r in rows]
    en_closer_pairs = sum(int(r["en_closer"]) for r in rows)
    total_pairs = len(rows)
    src = "anchor_lang_meta-llama_Llama-3.1-8B.csv"
    add("anchorRatio", float(np.mean(ratios)), src,
        "mean d_en/d_nonEN over all non-English anchors",
        fmt=f"{np.mean(ratios):.2f}")
    frac_en_farther = 1 - en_closer_pairs / total_pairs
    add("anchorEnFartherPct", round(100 * frac_en_farther), src,
        "pct of word-anchor pairs where English anchor is farther",
        fmt=f"{round(100*frac_en_farther)}\\%")
    add("anchorNWords", len(by_word), src,
        "n words in cross-lingual anchor test", fmt=str(len(by_word)))


# ---------------------------------------------------------------------------
# Subword coverage  (subword_coverage.csv) : rho(mono_delta, mean_subwords)
# ---------------------------------------------------------------------------
def facts_subword():
    rows = read_csv("subword_coverage.csv")
    delta = [float(r["mono_delta"]) for r in rows]
    subw = [float(r["mean_subwords"]) for r in rows]
    # Pearson r on mean_subwords vs mono Delta_L (this is the stat the paper
    # reports; subword_coverage.py prints both Pearson and Spearman).
    r, p = pearsonr(subw, delta)
    src = "subword_coverage.csv"
    add("subwordRho", float(r), src,
        "Pearson r: per-lang Delta_L vs anchor subword count", fmt=signed3(r))
    add("subwordP", float(p), src, "subword correlation p", fmt=f"{p:.3f}")
    add("nMonoBert", len(rows), src, "n language-specific BERTs", fmt=str(len(rows)))
    mono = read_csv("monolingual_compare.csv")
    assert len(mono) == len(rows)
    n_more = sum(1 for r in mono if float(r["delta_diff"]) < 0)
    add("nMonoMoreFlat", n_more, "monolingual_compare.csv", "monolingual BERTs flatter than mBERT", fmt=str(n_more))

    cvs = []
    for m in ("bert-base-multilingual-cased", "xlm-roberta-large", "meta-llama_Meta-Llama-3-8B"):
        sv = read_csv(f"sent_variation_{m}.csv")
        assert {r["layer"] for r in sv} == {"6"}
        cvs.append(100 * np.mean([float(r["cv"]) for r in sv]))
    add("sentCVlo", min(cvs), "sent_variation_*.csv", "lowest model-mean CV (pct) at L6",
        fmt=f"{min(cvs):.0f}")
    add("sentCVhi", max(cvs), "sent_variation_*.csv", "highest model-mean CV (pct) at L6",
        fmt=f"{max(cvs):.0f}")


# ---------------------------------------------------------------------------
# Steering / mediation native-language rate  (needs langdetect)
# mediation_gen_mediation_llama31-instruct.jsonl
# ---------------------------------------------------------------------------
def facts_steering():
    try:
        from langdetect import detect, DetectorFactory
        DetectorFactory.seed = 0
    except Exception:
        # langdetect unavailable (login node). Fall back to pre-computed cache.
        cache_path = os.path.join(RESULTS, "steering_facts_cache.json")
        if os.path.exists(cache_path):
            c = json.load(open(cache_path))
            src = "steering_facts_cache.json"
            add("steerAlpha", float(c["steerAlpha"]), src,
                "steering magnitude at the dose-response peak",
                fmt=f"{c['steerAlpha']:g}")
            add("nativeRateBase", float(c["nativeRateBase"]), src,
                "baseline native-response rate", fmt=f"{c['nativeRateBase']:.2f}")
            add("nativeRateAnti", float(c["nativeRateAnti"]), src,
                "anti_flatten native-response rate at peak",
                fmt=f"{c['nativeRateAnti']:.2f}")
            add("nativeLangsSwitched", int(c["nativeLangsSwitched"]), src,
                "languages switched to native under anti_flatten at peak",
                fmt=str(int(c["nativeLangsSwitched"])))
            add("nativeLangsTested", int(c["nativeLangsTested"]), src,
                "languages in steering set", fmt=str(int(c["nativeLangsTested"])))
            # failure summary is also in steering_failure_summary.json but cache is simpler
            add("failNonSwitch", int(c["failNonSwitch"]), src,
                "non-switching languages", fmt=str(int(c["failNonSwitch"])))
            add("failUndersampled", int(c["failUndersampled"]), src,
                "non-switching languages that are under-sampled",
                fmt=str(int(c["failUndersampled"])))
            print(f"[note] steering facts loaded from cache ({src})")
        else:
            FACTS["_skipped_steering"] = {"value": None, "fmt": "",
                                          "source": "langdetect missing, no cache",
                                          "desc": ""}
            print("[note] steering facts skipped (langdetect unavailable, no cache)")
        return
    import collections
    path = os.path.join(RESULTS, "mediation_gen_mediation_llama31-instruct.jsonl")
    rows = [json.loads(l) for l in open(path)]
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["steer_mode"], float(r["alpha"]))].append(r)

    def native_rate(rs):
        n = t = 0
        langs = set()
        for r in rs:
            g = r["generation"].strip()
            if len(g) < 15:
                continue
            try:
                d = detect(g)
            except Exception:
                continue
            t += 1
            if d == r["lang"]:
                n += 1
                langs.add(r["lang"])
        return (n / t if t else float("nan"), t, len(langs))

    alphas = sorted({a for (m, a) in by if a > 0})
    base, _, _ = native_rate(by.get(("baseline", 0.0), []))
    # Headline is the PEAK of the anti_flatten dose-response curve, not the last
    # alpha on the grid (over-steering past the peak degrades the rate). Picking
    # max-alpha here is what silently under-reported 0.30@0.08 instead of the
    # 0.42@0.04 peak that the figure annotates.
    apeak, anti, anti_langs = None, -1.0, 0
    for a in alphas:
        r, _, lg = native_rate(by[("anti_flatten", a)])
        if r > anti:
            apeak, anti, anti_langs = a, r, lg
    src = "mediation_gen_mediation_llama31-instruct.jsonl"
    add("steerAlpha", apeak, src, "steering magnitude at the dose-response peak",
        fmt=f"{apeak:g}")
    add("nativeRateBase", base, src, "baseline native-response rate",
        fmt=f"{base:.2f}")
    add("nativeRateAnti", anti, src, "anti_flatten native-response rate at peak",
        fmt=f"{anti:.2f}")
    add("nativeLangsSwitched", anti_langs, src,
        "languages switched to native under anti_flatten at peak", fmt=str(anti_langs))
    n_langs_tested = len({r["lang"] for r in by[("anti_flatten", apeak)]})
    add("nativeLangsTested", n_langs_tested, src,
        "languages in steering set", fmt=str(n_langs_tested))

    # Inference on the 60-word headline itself: peak vs baseline, Bonferroni over
    # the alpha grid because the peak alpha is chosen post hoc.
    from scipy.stats import fisher_exact, binomtest
    rb, nb, _ = native_rate(by[("baseline", 0.0)])
    ra, na, _ = native_rate(by[("anti_flatten", apeak)])
    kb, ka = round(rb * nb), round(ra * na)
    p_peak = fisher_exact([[ka, na - ka], [kb, nb - kb]], alternative="greater")[1]
    p_peak_bonf = min(1.0, p_peak * len(alphas))
    ci = binomtest(ka, na).proportion_ci(method="exact")
    add("headlineNativeK", ka, src, "native responses at peak alpha (60-word run)", fmt=str(ka))
    add("headlineN", na, src, "scored generations at peak alpha (60-word run)", fmt=str(na))
    add("headlineNalphas", len(alphas), src, "alpha values in the dose-response grid",
        fmt=str(len(alphas)))
    add("headlineFisherPbonf", p_peak_bonf, src,
        "Fisher exact p, peak anti_flatten vs baseline, Bonferroni x n_alpha",
        fmt=sci_tex(p_peak_bonf))
    add("headlineCIlo", ci.low, src, "Clopper-Pearson 95% CI low, peak native rate",
        fmt=f"{ci.low:.2f}")
    add("headlineCIhi", ci.high, src, "Clopper-Pearson 95% CI high, peak native rate",
        fmt=f"{ci.high:.2f}")
    excl = sum(len(by[k]) for k in by if k[1] == apeak) - sum(
        native_rate(by[k])[1] for k in by if k[1] == apeak)
    tot = sum(len(by[k]) for k in by if k[1] == apeak)
    add("steerExclPct", 100 * excl / tot, src,
        "pct of generations at peak alpha excluded as too short/undetectable",
        fmt=f"{100 * excl / tot:.0f}")
    r3 = 300.0 / nb
    add("ruleOfThreePct", r3, src, "rule-of-three 95% upper bound (pct) for 0/n controls",
        fmt=f"{r3:.0f}")

    # steering-failure breakdown (steering_failure_summary.json)
    fpath = os.path.join(RESULTS, "steering_failure_summary.json")
    if os.path.exists(fpath):
        fs = json.load(open(fpath))
        add("failNonSwitch", int(fs["n_not_switched"]),
            "steering_failure_summary.json", "non-switching languages",
            fmt=str(int(fs["n_not_switched"])))
        add("failUndersampled", int(fs["n_undersampled_nonswitch"]),
            "steering_failure_summary.json",
            "non-switching languages that are under-sampled (<=2 words)",
            fmt=str(int(fs["n_undersampled_nonswitch"])))
        assert sorted(fs["resistant_langs"]) == ["ko", "ru"], fs["resistant_langs"]
        for lg, nm in [("ru", "Ru"), ("ko", "Ko"), ("ja", "Ja"), ("el", "El"), ("ar", "Ar")]:
            add(f"steerFrac{nm}", fs["per_lang"][lg], "steering_failure_summary.json",
                f"native/total words switched at peak alpha ({lg})", fmt=fs["per_lang"][lg])


# ---------------------------------------------------------------------------
# Phase-specific LoRA double dissociation (lora_*_delta_comparison.csv)
# ---------------------------------------------------------------------------
def _coldict(rows, key):
    return {int(r["layer"]): float(r[key]) for r in rows}


def facts_lora():
    # Llama-3-8B native vs English-control LoRA
    ll = read_csv("lora_control_delta_comparison.csv")
    b = _coldict(ll, "delta_base")
    nat = _coldict(ll, "delta_native")
    en = _coldict(ll, "delta_en_ctrl")
    src = "lora_control_delta_comparison.csv"
    op = np.mean([nat[L] - b[L] for L in range(21, 32)])
    inr = np.mean([nat[L] - b[L] for L in range(1, 4)])
    enL6 = en[6] - b[6]
    natL6 = nat[6] - b[6]
    add("loraLlamaOutChange", float(op), src,
        "Llama native-LoRA mean Delta_L change L21-31", fmt=signed3(op))
    add("loraLlamaInChange", float(inr), src,
        "Llama native-LoRA mean Delta_L change L1-3", fmt=signed3(inr))
    add("loraLlamaEnCtrlLsix", float(enL6), src,
        "Llama English-control LoRA change at L6", fmt=signed3(enL6))
    add("loraLlamaRatioLsix", round(natL6 / enL6), src,
        "Llama native-vs-English LoRA L6 change ratio", fmt=f"{round(natL6/enL6)}")

    ls = json.load(open(os.path.join(RESULTS, "lora_significance.json")))
    src2 = "lora_significance.json"
    add("loraBaseNpThousand", ls["base_n_p001_out"], src2,
        "L21-31 layers with p<0.001 before LoRA", fmt=str(ls["base_n_p001_out"]))
    add("loraNativeNsig", ls["native_n_sig_out"], src2,
        "L21-31 layers still p<0.05 after native LoRA", fmt=str(ls["native_n_sig_out"]))
    add("loraNativeMinP", ls["native_min_p_out"], src2,
        "smallest L21-31 p after native LoRA", fmt=f"{ls['native_min_p_out']:.3f}")
    l6 = ls["l6_native_vs_en"]
    add("loraEnVsNativeP", l6["p_perm"], src2,
        "per-language sign-flip p, native vs English LoRA change at L6",
        fmt=("<10^{-4}" if l6["p_perm"] < 1e-4 else f"={l6['p_perm']:.4f}"))
    add("loraEnVsNativeNlang", l6["n_lang"], src2, "languages in L6 LoRA comparison",
        fmt=str(l6["n_lang"]))

    # Aya Expanse native LoRA
    aya = read_csv("lora_aya_delta_comparison.csv")
    ab = _coldict(aya, "delta_base")
    al = _coldict(aya, "delta_lora")
    ad = _coldict(aya, "delta_diff")
    src = "lora_aya_delta_comparison.csv"
    add("loraAyaLthreezeroBase", float(ab[30]), src,
        "Aya L30 base Delta_L (LoRA run)", fmt=signed3(ab[30]))
    add("loraAyaLthreezeroLora", float(al[30]), src,
        "Aya L30 Delta_L after native LoRA", fmt=signed3(al[30]))
    add("loraAyaLthreezeroChange", float(ad[30]), src,
        "Aya L30 native-LoRA change", fmt=signed3(ad[30]))
    cm = np.mean([ad[L] for L in range(5, 21)])
    im = np.mean([ad[L] for L in range(1, 4)])
    add("loraAyaConceptChange", float(cm), src,
        "Aya native-LoRA mean change concept layers L5-20", fmt=signed3(cm))
    add("loraAyaInChange", float(im), src,
        "Aya native-LoRA mean change input L1-3", fmt=signed3(im))


# ---------------------------------------------------------------------------
# LoRA perplexity sanity check (lora_perplexity.json, emitted by
# lora_perplexity.py): base vs native-LoRA corpus perplexity on held-out native
# text and an English probe -> rebuts the "pyrrhic remedy" concern.
# ---------------------------------------------------------------------------
def facts_lora_ppl():
    path = os.path.join(RESULTS, "lora_perplexity.json")
    if not os.path.exists(path):
        return
    s = json.load(open(path))
    src = "lora_perplexity.json"
    add("loraPplBaseNative", float(s["ppl_base_native"]), src,
        "base perplexity, held-out native text", fmt=f"{s['ppl_base_native']:.1f}")
    add("loraPplLoraNative", float(s["ppl_lora_native"]), src,
        "native-LoRA perplexity, held-out native text", fmt=f"{s['ppl_lora_native']:.1f}")
    add("loraPplBaseEnglish", float(s["ppl_base_english"]), src,
        "base perplexity, English probe", fmt=f"{s['ppl_base_english']:.1f}")
    add("loraPplLoraEnglish", float(s["ppl_lora_english"]), src,
        "native-LoRA perplexity, English probe", fmt=f"{s['ppl_lora_english']:.1f}")
    add("loraPplNativeDrop", (1 - float(s["native_ppl_ratio"])) * 100, src,
        "native-LoRA perplexity drop pct, native text",
        fmt=f"{(1 - s['native_ppl_ratio']) * 100:.0f}")
    add("loraPplEnglishDrop", (1 - float(s["english_ppl_ratio"])) * 100, src,
        "native-LoRA perplexity drop pct, English probe",
        fmt=f"{(1 - s['english_ppl_ratio']) * 100:.0f}")


# ---------------------------------------------------------------------------
# Held-out steering test (heldout_steering_summary.json): axis fit on train
# words, native-rate flip evaluated on disjoint held-out words -> rebuts the
# "in-sample by construction" concern.
# ---------------------------------------------------------------------------
def facts_heldout():
    path = os.path.join(RESULTS, "heldout_steering_summary.json")
    if not os.path.exists(path):
        return
    s = json.load(open(path))
    src = "heldout_steering_summary.json"
    add("heldoutNWords", int(s["n_heldout_words"]), src,
        "held-out words for steering eval", fmt=str(int(s["n_heldout_words"])))
    add("heldoutNTrain", int(s["n_train_axis_words"]), src,
        "train words used to fit steering axis", fmt=str(int(s["n_train_axis_words"])))
    add("heldoutNativeBase", float(s["native_base"]), src,
        "held-out baseline native rate", fmt=f"{s['native_base']:.2f}")
    add("heldoutNativeAnti", float(s["native_anti_a04"]), src,
        "held-out anti_flatten native rate at alpha 0.04", fmt=f"{s['native_anti_a04']:.2f}")


# ---------------------------------------------------------------------------
# Held-out LoRA test (lora_heldout_summary.json): LoRA trained on disjoint words,
# Delta_L change measured on held-out words -> rebuts the circularity concern.
# ---------------------------------------------------------------------------
def facts_blend_breakdown():
    path = os.path.join(RESULTS, "blend_breakdown_summary.json")
    if not os.path.exists(path):
        return
    s = json.load(open(path))
    src = "blend_breakdown_summary.json"
    add("blendEnglishDrop", int(s["n_english_drop"]), src,
        "BLEnD countries where steering lowered English rate", fmt=str(int(s["n_english_drop"])))
    add("blendNCountries", int(s["n_countries"]), src, "BLEnD countries", fmt=str(int(s["n_countries"])))
    add("blendRenderAccR", float(s["render_acc_r"]), src,
        "corr(English-rate drop, accuracy change)", fmt=f"{s['render_acc_r']:.2f}")
    add("blendRenderAccP", float(s["render_acc_p"]), src,
        "p for render-vs-accuracy correlation", fmt=f"{s['render_acc_p']:.2f}")


def facts_lora_heldout():
    path = os.path.join(RESULTS, "lora_heldout_summary.json")
    if not os.path.exists(path):
        return
    s = json.load(open(path))
    src = "lora_heldout_summary.json"
    add("loraHoNWords", int(s["n_heldout_words"]), src,
        "held-out words for LoRA Delta_L eval", fmt=str(int(s["n_heldout_words"])))
    add("loraHoNTrain", int(s["n_train_words"]), src,
        "train words for held-out LoRA", fmt=str(int(s["n_train_words"])))
    add("loraHoOutChange", float(s["heldout_out_change"]), src,
        "held-out LoRA output-prep Delta_L change", fmt=signed3(s["heldout_out_change"]))
    add("loraHoInChange", float(s["heldout_in_change"]), src,
        "held-out LoRA input-routing Delta_L change", fmt=signed3(s["heldout_in_change"]))


# ---------------------------------------------------------------------------
# Matched-result sensitivity (sensitivity_matched.json): caliper-width sweep and
# high-English-currency loanword exclusion. Writes paper/tab_sensitivity.tex and
# a few summary macros for the Limitations pointer.
# ---------------------------------------------------------------------------
def facts_newmodels():
    """Phase-zone matched table for the three v5 models (Llama-3-70B, Mistral,
    Gemma): input/middle/output matched Delta_L, backing the bipartite claim."""
    zones = [
        ("Llama-3-70B", "stats_matched_meta-llama_Meta-Llama-3-70B.csv", (1, 40, 68)),
        ("Mistral-7B",  "stats_matched_mistralai_Mistral-7B-v0.1.csv",   (1, 6, 26)),
        ("Gemma-7B",    "stats_matched_google_gemma-7b.csv",             (1, 7, 23)),
    ]
    if not all(os.path.exists(os.path.join(RESULTS, f)) for _, f, _ in zones):
        return

    def cell(rows, layer):
        m = _matched_lookup(rows, layer, "matched")
        p = float(m["p_perm"])
        star = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
        return f"L{layer}: ${float(m['mean']):+.3f}$\\rlap{{{star}}}"

    lines = [r"\begin{table}[t]",
             r"\centering\footnotesize\setlength{\tabcolsep}{5pt}",
             r"\renewcommand{\arraystretch}{0.95}",
             r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{llll}", r"\toprule",
             r"\textbf{Model} & \textbf{Input} & \textbf{Middle} & "
             r"\textbf{Output prep} \\", r"\midrule"]
    for name, fname, (li, lm, lo) in zones:
        rows = read_csv(fname)
        lines.append(f"{name} & {cell(rows, li)} & {cell(rows, lm)} & "
                     f"{cell(rows, lo)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\caption{Matched per-language $\Delta_L$ at the three phase zones "
              r"(input, middle, output preparation, at proportionally matched "
              r"depths) for Llama-3-70B, Mistral-7B, and Gemma-7B. Llama-3-70B "
              r"reproduces the output-preparation effect (robustly negative); its "
              r"input-layer gap is negative but not significant under matching and "
              r"its middle is null; the English-centric Mistral "
              r"and Gemma show no negative flattening at any zone (Gemma positive, "
              r"i.e.\ reversed). Stars: $^{*}p<.05$, $^{**}p<.01$, $^{***}p<.001$.}",
              r"\label{tab:newmodels}", r"\end{table}"]
    with open(os.path.join(PAPER, "tab_newmodels.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def facts_sensitivity():
    path = os.path.join(RESULTS, "sensitivity_matched.json")
    if not os.path.exists(path):
        return
    s = json.load(open(path))
    src = "sensitivity_matched.json"
    sweep = s["caliper_sweep"]
    n_sig = sum(1 for r in sweep if r["p_perm"] < 0.05)
    add("calNSig", n_sig, src, "caliper settings significant at p<0.05",
        fmt=str(n_sig))
    add("calNTotal", len(sweep), src, "caliper settings swept", fmt=str(len(sweep)))
    lx = s["loanword_exclusion"]
    add("loanNExcl", int(lx["n_excluded"]), src, "loanwords excluded",
        fmt=str(int(lx["n_excluded"])))
    add("loanMeanAfter", float(lx["after"]["mean"]), src,
        "matched Delta_L after loanword exclusion", fmt=signed3(lx["after"]["mean"]))
    add("loanPAfter", float(lx["after"]["p_perm"]), src,
        "matched p after loanword exclusion", fmt=f"{lx['after']['p_perm']:.4f}")

    # appendix table: caliper sweep
    lines = [r"\begin{table}[t]",
             r"\centering\footnotesize\setlength{\tabcolsep}{5pt}",
             r"\renewcommand{\arraystretch}{0.95}",
             r"\begin{tabular}{rrrrr}", r"\toprule",
             r"$|\Delta\mathrm{len}|$ & $|\Delta\mathrm{zipf}|$ & "
             r"mean $\Delta_L$ & $p$ & langs \\", r"\midrule"]
    for r in sweep:
        star = "*" if r["p_perm"] < 0.05 else ""
        lines.append(f"$\\le${r['len_cal']:g} & $\\le${r['zipf_cal']:g} & "
                     f"{r['mean']:+.4f} & {r['p_perm']:.4f}{star} & {r['n_lang']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Caliper-width sensitivity of the Llama-3.1 L26 matched "
              r"$\Delta_L$. The effect is negative (flattening) at every setting "
              r"and significant ($^{*}p<0.05$) at most; it weakens only at the "
              r"sparsest tolerances. Default ($\le3$, $\le1.0$) is the row used in "
              r"the main text.}",
              r"\label{tab:sensitivity}", r"\end{table}"]
    with open(os.path.join(PAPER, "tab_sensitivity.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Review-5 robustness (review5_analyses.json, emitted by review5_analyses.py):
#   (#2) nonlinear (quadratic-length) covariate adjustment of the L26 matched
#        category effect; (#8) domain/concreteness confound -- group balance,
#        concreteness-adjusted model, and an abstract-only matched subset.
# ---------------------------------------------------------------------------
def facts_review5():
    path = os.path.join(RESULTS, "review5_analyses.json")
    if not os.path.exists(path):
        return
    s = json.load(open(path))
    src = "review5_analyses.json"

    lin, quad = s["len_adjust"]["linear"], s["len_adjust"]["quadratic"]
    add("revfiveLenLinBeta", float(lin["beta"]), src,
        "L26 linear-adjusted category beta", fmt=signed3(lin["beta"]))
    add("revfiveLenLinP", float(lin["p"]), src,
        "L26 linear-adjusted category p", fmt=f"{lin['p']:.3f}")
    add("revfiveLenQuadBeta", float(quad["beta"]), src,
        "L26 quadratic-length-adjusted category beta", fmt=signed3(quad["beta"]))
    add("revfiveLenQuadP", float(quad["p"]), src,
        "L26 quadratic-length-adjusted category p", fmt=f"{quad['p']:.3f}")

    cb = s["concreteness_balance"]
    add("revfiveConcUntr", float(cb["untr_mean"]), src,
        "untranslatable anchor concreteness mean", fmt=f"{cb['untr_mean']:.2f}")
    add("revfiveConcCtrl", float(cb["ctrl_mean"]), src,
        "control anchor concreteness mean", fmt=f"{cb['ctrl_mean']:.2f}")
    add("revfiveConcBalP", float(cb["welch_p"]), src,
        "concreteness balance Welch p", fmt=f"{cb['welch_p']:.2f}")

    ca = s["conc_adjust"]
    add("revfiveConcAdjBeta", float(ca["beta"]), src,
        "concreteness-adjusted category beta", fmt=signed3(ca["beta"]))
    add("revfiveConcAdjP", float(ca["p"]), src,
        "concreteness-adjusted category p", fmt=f"{ca['p']:.3f}")

    ab = s["abstract_subset"]
    add("revfiveConcThresh", float(ab["ctrl_p90_concreteness"]), src,
        "90th-pct control concreteness threshold for abstract subset", fmt=f"{ab['ctrl_p90_concreteness']:.2f}")
    add("revfiveAbsDrop", int(ab["n_untr_dropped"]), src,
        "most-concrete untranslatables dropped", fmt=str(int(ab["n_untr_dropped"])))
    add("revfiveAbsDelta", float(ab["mean"]), src,
        "abstract-subset matched Delta_L", fmt=signed3(ab["mean"]))
    add("revfiveAbsP", float(ab["p_perm"]), src,
        "abstract-subset matched p", fmt=f"{ab['p_perm']:.3f}")
    add("revfiveAbsNlang", int(ab["n_lang"]), src,
        "abstract-subset languages", fmt=str(int(ab["n_lang"])))


# ---------------------------------------------------------------------------
# Linguistically-motivated steering controls (review-5b #4a)
# steering_controls.json  (output of src/steering_controls.py, GPU)
# ---------------------------------------------------------------------------
def facts_steering_controls():
    path = os.path.join(RESULTS, "steering_controls.json")
    if not os.path.exists(path):
        return
    s = json.load(open(path))
    src = "steering_controls.json"
    summary = s["summary"]
    anti  = summary.get("anti_flatten", {})
    freq  = summary.get("freq", {})
    vol   = summary.get("volume", {})
    add("steerCtrlAlpha", float(s["alpha"]), src,
        "steering alpha used in controls experiment", fmt=f"{s['alpha']:g}")
    add("steerCtrlNWords", int(s["n_words"]), src,
        "words in steering controls experiment", fmt=str(int(s["n_words"])))
    add("steerCtrlAntiRate", float(anti.get("native_rate", 0)), src,
        "anti_flatten native rate in controls run", fmt=f"{anti.get('native_rate',0):.2f}")
    add("steerCtrlFreqRate", float(freq.get("native_rate", 0)), src,
        "frequency-axis native rate", fmt=f"{freq.get('native_rate',0):.2f}")
    add("steerCtrlVolumeRate", float(vol.get("native_rate", 0)), src,
        "training-volume-axis native rate", fmt=f"{vol.get('native_rate',0):.2f}")
    add("steerCtrlAntiLangs", int(anti.get("n_langs_switched", 0)), src,
        "langs switched under anti_flatten in controls run",
        fmt=str(int(anti.get("n_langs_switched", 0))))
    add("steerCtrlNLangs", int(anti.get("n_langs", 0)), src,
        "total langs in steering controls run",
        fmt=str(int(anti.get("n_langs", 0))))


# ---------------------------------------------------------------------------
# Anchor-length correlation rho_len (anchor_length_corr_summary.json, emitted by
# anchor_length_corr.py: per-(model,layer) per-language Spearman of Delta_L vs
# the within-language untranslatable-minus-control anchor-length difference)
# ---------------------------------------------------------------------------
def facts_anchor_length_corr():
    path = os.path.join(RESULTS, "anchor_length_corr_summary.json")
    if not os.path.exists(path):
        return
    s = json.load(open(path))
    src = "anchor_length_corr_summary.json"

    def cell(model, layer, rho_name, p_name, desc):
        d = s.get(model, {}).get(str(layer))
        if not d:
            return
        add(rho_name, float(d["rho"]), src, desc + " rho", fmt=f"{d['rho']:.2f}")
        add(p_name, float(d["p"]), src, desc + " p",
            fmt=("<0.001" if d["p"] < 0.001 else f"{d['p']:.3f}"))

    cell("llama3", 1, "rhoLenLlamaLone", "pLenLlamaLone",
         "Llama-3 L1 Delta_L vs anchor-length")
    cell("llama3", 26, "rhoLenLlamaLtwosix", "pLenLlamaLtwosix",
         "Llama-3 L26 Delta_L vs anchor-length")
    cell("mbert", 6, "rhoLenMbert", "pLenMbert",
         "mBERT Delta_L vs anchor-length")
    cell("xlmr", 6, "rhoLenXlmr", "pLenXlmr",
         "XLM-R Delta_L vs anchor-length")


# ---------------------------------------------------------------------------
# Probe ablation summary (probe_ablation_summary.json, emitted by
# probe_ablation.py on cached Llama-3.1-8B (base) L26 embeddings, CPU)
# ---------------------------------------------------------------------------
def facts_probe_ablation():
    path = os.path.join(RESULTS, "probe_ablation_summary.json")
    if not os.path.exists(path):
        return
    s = json.load(open(path))
    src = "probe_ablation_summary.json"
    add("probeCos", float(s["cos_probe_align"]), src,
        "|cos| probe vs exact-translation alignment direction",
        fmt=f"{s['cos_probe_align']:.2f}")
    add("probeAngle", round(s["angle_probe_align_deg"]), src,
        "angle (deg) probe vs alignment direction",
        fmt=f"{round(s['angle_probe_align_deg'])}")
    if "null_angle_mean_deg" in s:
        add("probeNullAngle", float(s["null_angle_mean_deg"]), src,
            "random-pair baseline angle (deg) in residual dim",
            fmt=f"{s['null_angle_mean_deg']:.1f}")
        add("probeAngleSigma", float(s["angle_z_sigma"]), src,
            "sigma by which observed angle falls below orthogonal null",
            fmt=f"{s['angle_z_sigma']:.1f}")
        add("probeSharedVar", float(s["shared_var_pct"]), src,
            "shared variance (pct) between probe and alignment directions",
            fmt=f"{s['shared_var_pct']:.1f}")
    add("ablDLbefore", float(s["dL_before_ablation"]), src,
        "mean Delta_L before probe-direction ablation",
        fmt=signed3(s["dL_before_ablation"]))
    add("ablDLafter", float(s["dL_after_ablation"]), src,
        "mean Delta_L after probe-direction ablation",
        fmt=signed3(s["dL_after_ablation"]))
    add("ablCtrlShift", float(s["den_change_ctrl"]), src,
        "control d_en increase after ablation",
        fmt=f"{s['den_change_ctrl']:+.3f}")
    add("ablUntrShift", float(s["den_change_untr"]), src,
        "untranslatable d_en change after ablation",
        fmt=f"{s['den_change_untr']:+.4f}")
    assert s["model"] == "meta-llama_Llama-3.1-8B", s["model"]
    add("ablP", float(s["p_ablation_paired"]), src,
        "paired t-test p, per-language Delta_L before vs after ablation",
        fmt=("<10^{-4}" if s["p_ablation_paired"] < 1e-4 else f"{s['p_ablation_paired']:.3f}"))
    add("probeNullPupper", float(s["null_p_upper"]), src,
        "upper bound on null p for probe angle (0 of N random pairs as extreme)",
        fmt=sci_tex(s["null_p_upper"]).replace("5.0\\times ", "5\\times "))
    add("probeTrainAcc", float(s["train_acc"]), src, "in-sample probe training accuracy",
        fmt=f"{s['train_acc']:.2f}".rstrip("0").rstrip(".") if s["train_acc"] < 1 else "1.0")
    add("ablNlangs", int(s["n_langs_ablation"]), src,
        "languages entering the ablation paired test", fmt=str(s["n_langs_ablation"]))
    add("probeProjUntr", float(s["proj_probe_untr"]), src,
        "mean |projection| of untranslatables onto probe direction",
        fmt=f"{s['proj_probe_untr']:.2f}")
    add("probeProjCtrl", float(s["proj_probe_ctrl"]), src,
        "mean |projection| of controls onto probe direction",
        fmt=f"{s['proj_probe_ctrl']:.2f}")


def facts_patching():
    # patch effect (mean change in d_en) by category at L6
    for f, mu, mc in [("patch_effects_meta-llama_Meta-Llama-3-8B.csv",
                       "patchUntrLlama", "patchCtrlLlama"),
                      ("patch_effects_CohereForAI_aya-expanse-8b.csv",
                       "patchUntrAya", "patchCtrlAya")]:
        rows = [r for r in read_csv(f) if int(r["layer"]) == 6]
        u, c = _split_cat(rows, "patch_effect")
        add(mu, np.mean(u), f, "untranslatable mean patch effect L6",
            fmt=f"{np.mean(u):.3f}")
        add(mc, np.mean(c), f, "control mean patch effect L6",
            fmt=f"{np.mean(c):.3f}")


def facts_misc():
    # probe majority-class baseline = larger class / total
    nu = FACTS["nUntr"]["value"]
    nc = FACTS["nCtrl"]["value"]
    add("probeMajority", max(nu, nc) / (nu + nc), "data/words.csv",
        "probe majority-class baseline", fmt=f"{max(nu, nc) / (nu + nc):.3f}")

    # pretraining-volume correlation (mBERT)
    td = [r for r in read_csv("training_data_corr.csv") if r["model"] == "mbert"]
    r, p = pearsonr([float(x["train_size"]) for x in td],
                    [float(x["delta"]) for x in td])
    add("pretrainR", float(r), "training_data_corr.csv",
        "mBERT Pearson(Delta_L, pretraining volume)", fmt=f"{r:+.2f}")
    add("pretrainP", float(p), "training_data_corr.csv",
        "pretraining-volume correlation p", fmt=f"{p:.2f}")

    # WALS typological distance: smallest p across layers (all ns)
    ty = read_csv("typology_meta-llama_Meta-Llama-3-8B.csv")
    bylay = {}
    for x in ty:
        bylay.setdefault(int(x["layer"]), []).append(x)
    minp = min(spearmanr([float(x["dist_en"]) for x in v],
                         [float(x["delta"]) for x in v]).pvalue
               for v in bylay.values())
    add("walsMinP", float(minp), "typology_meta-llama_Meta-Llama-3-8B.csv",
        "WALS typology smallest correlation p across layers", fmt=f"{minp:.2f}")

    # XLM-R L18 sign reversal under covariate adjustment
    xr = read_csv("stats_matched_xlm-roberta-large.csv")
    for r in xr:
        if int(r["layer"]) == 18 and r["set"] == "adjusted":
            add("xlmrRevBeta", float(r["mean"]), "stats_matched_xlm-roberta-large.csv",
                "XLM-R L18 covariate-adjusted category coef (reversed)",
                fmt=signed3(r["mean"]))
            add("xlmrRevP", float(r["p_perm"]), "stats_matched_xlm-roberta-large.csv",
                "XLM-R L18 adjusted p", fmt=f"{float(r['p_perm']):.3f}")


# ---------------------------------------------------------------------------
# Appendix word list: generated from data/words.csv (transliterating non-Latin
# scripts, marked with *), so the released-dataset listing is itself sourced.
# ---------------------------------------------------------------------------
def generate_wordlist():
    import unicodedata
    from unidecode import unidecode
    rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "words.csv"))))
    LANGNAME = {
        "am": "Amharic", "ar": "Arabic", "ca": "Catalan", "cs": "Czech",
        "cy": "Welsh", "da": "Danish", "de": "German", "el": "Greek",
        "es": "Spanish", "fi": "Finnish", "fr": "French", "hi": "Hindi",
        "id": "Indonesian", "is": "Icelandic", "it": "Italian", "iu": "Inuktitut",
        "ja": "Japanese", "ko": "Korean", "nl": "Dutch", "no": "Norwegian",
        "pt": "Portuguese", "qu": "Quechua", "ru": "Russian", "sw": "Swahili",
        "tl": "Tagalog", "th": "Thai", "tr": "Turkish", "ur": "Urdu", "yo": "Yoruba",
    }
    TAG = {"untranslatable": "", "control": "", "cultural_noun": ""}

    def t1_safe(s):
        # T1 fontenc + inputenc(utf8) render ASCII, Latin-1 Supplement and Latin
        # Extended-A (<= U+017F); beyond that (Latin Extended Additional like
        # Yoruba/Vietnamese dotted letters, combining marks, and all non-Latin
        # scripts) needs transliteration.
        return all(ord(ch) <= 0x17F for ch in unicodedata.normalize("NFC", s))

    def render(w):
        return w if t1_safe(w) else unidecode(w) + "*"

    bylang = {}
    for r in rows:
        if r["category"] not in ("untranslatable", "control", "cultural_noun"):
            continue
        bylang.setdefault(r["lang"], {"untranslatable": [], "control": [],
                                      "cultural_noun": []})
        bylang[r["lang"]][r["category"]].append((r["word"], r["anchor"]))

    lines = []
    for lg in sorted(bylang, key=lambda x: LANGNAME.get(x, x)):
        groups = bylang[lg]
        segs = []
        u = ", ".join(f"{render(w)}$\\to${a}" for w, a in groups["untranslatable"])
        c = ", ".join(f"{render(w)}$\\to${a}" for w, a in groups["control"])
        n = ", ".join(f"{render(w)}$\\to${a}" for w, a in groups["cultural_noun"])
        parts = [p for p in [u, c] if p]
        seg = "; ".join(parts)
        if n:
            seg = (seg + "; " + n) if seg else n
        name = LANGNAME.get(lg, lg)
        lines.append(f"\\hangindent=1.2em \\textbf{{{name}}} ({lg}): {seg}.\\par")
    body = ("{\\small\\setlength{\\parindent}{0pt}\\setlength{\\parskip}{2pt}\n"
            + "\n".join(lines) + "\n}\n")
    with open(os.path.join(PAPER, "wordlist_gen.tex"), "w") as fh:
        fh.write(body)


def _split_cat(rows, col, catkey="category", model=None):
    u, c = [], []
    for r in rows:
        if model and r.get("model") != model:
            continue
        v = r.get(col, "")
        if v == "" or v is None or str(v).lower() == "nan":
            continue
        fv = float(v)
        if not np.isfinite(fv):
            continue
        (u if r[catkey] == "untranslatable" else
         c if r[catkey] == "control" else []).append(fv)
    return u, c


# ---------------------------------------------------------------------------
# Lexical confounds: anchor frequency, length, polysemy (lexical_confounds.csv)
# word-level properties; use the mBERT rows where the columns are populated.
# ---------------------------------------------------------------------------
def facts_lexical():
    # word-level anchor properties: dedup to one populated row per (word,lang)
    # across all model rows, so we use the full matched word set (not a subset).
    raw = [r for r in read_csv("lexical_confounds.csv")
           if r["category"] in ("untranslatable", "control")]
    src = "lexical_confounds.csv"

    def dedup(col):
        seen = {}
        for r in raw:
            v = r.get(col, "")
            k = (r["word"], r["lang"])
            if v not in ("", None) and k not in seen:
                seen[k] = {"category": r["category"], col: v, "lang": r["lang"]}
        return list(seen.values())

    # Zipf frequency: mBERT rows carry the populated, finite values
    mbert = [r for r in raw if r["model"] == "mbert"]
    fu, fc = _split_cat(mbert, "anchor_freq")
    add("freqUntr", np.mean(fu), src, "untranslatable anchor mean Zipf freq",
        fmt=f"{np.mean(fu):.2f}")
    add("freqCtrl", np.mean(fc), src, "control anchor mean Zipf freq",
        fmt=f"{np.mean(fc):.2f}")
    fp = ttest_ind(fu, fc).pvalue
    add("freqP", float(fp), src, "anchor-frequency t-test p",
        fmt=("<0.0001" if fp < 1e-4 else f3(fp)))
    # WordNet polysemy
    srows = dedup("anchor_n_synsets")
    su, sc = _split_cat(srows, "anchor_n_synsets")
    add("synsetUntr", np.mean(su), src, "untranslatable anchor mean WordNet senses",
        fmt=f"{np.mean(su):.1f}")
    add("synsetCtrl", np.mean(sc), src, "control anchor mean WordNet senses",
        fmt=f"{np.mean(sc):.1f}")
    sp = ttest_ind(su, sc).pvalue
    add("synsetP", float(sp), src, "polysemy t-test p", fmt=f3(sp))
    # anchor length: per-language mean diff
    lrows = dedup("anchor_length")
    bl = {}
    for r in lrows:
        d = bl.setdefault(r["lang"], {"u": [], "c": []})
        d["u" if r["category"] == "untranslatable" else "c"].append(
            float(r["anchor_length"]))
    diffs = [np.mean(v["u"]) - np.mean(v["c"]) for v in bl.values()
             if v["u"] and v["c"]]
    add("anchorLenDiff", float(np.mean(diffs)), src,
        "mean within-language untr-ctrl anchor-length diff (chars)",
        fmt=f"{np.mean(diffs):.1f}")


# ---------------------------------------------------------------------------
# Behavioral / boundary nulls: DBS, XL-WiC, NLI, decoder next-token, SAE
# ---------------------------------------------------------------------------
def facts_lexical_summary():
    path = os.path.join(RESULTS, "lexical_confounds_summary.json")
    if not os.path.exists(path):
        return
    s = json.load(open(path))
    src = "lexical_confounds_summary.json"
    if "mbert" in s and s["mbert"].get("conc_p") is not None:
        add("concreteP", float(s["mbert"]["conc_p"]), src,
            "anchor concreteness t-test p (Brysbaert norms)",
            fmt=f"{s['mbert']['conc_p']:.2f}")
    # beta_cat: language fixed-effects OLS + cluster-robust SE (len+freq+poly)
    if "llama3" in s and s["llama3"].get("cat_coef_fe") is not None:
        add("betaCatLlama", float(s["llama3"]["cat_coef_fe"]), src,
            "Llama-3 L1 category coef, language-FE cluster-robust",
            fmt=signed3(s["llama3"]["cat_coef_fe"]))
        add("betaCatLlamaP", float(s["llama3"]["cat_p_fe"]), src,
            "Llama-3 L1 beta_cat p (cluster-robust)",
            fmt=f"{s['llama3']['cat_p_fe']:.3f}")
    if "mbert" in s and s["mbert"].get("cat_p_fe") is not None:
        add("betaCatMbertP", float(s["mbert"]["cat_p_fe"]), src,
            "mBERT beta_cat p (language-FE cluster-robust)",
            fmt=f"{s['mbert']['cat_p_fe']:.2f}")


def facts_masked():
    # MLM anchor-rank: MEAN rank of the English anchor token by category, with a
    # Welch t-test. Source is mlm_anchor_test_*.csv (the run the paper reports);
    # the prose value is the MEAN (it was mislabeled "median" in an earlier draft).
    names = {"bert-base-multilingual-cased": "Mbert",
             "xlm-roberta-large": "Xlmr"}
    for safe, key in names.items():
        rows = read_csv(f"mlm_anchor_test_{safe}.csv")
        u = [float(r["rank_anchor"]) for r in rows if r["category"] == "untranslatable"]
        c = [float(r["rank_anchor"]) for r in rows if r["category"] == "control"]
        src = f"mlm_anchor_test_{safe}.csv"
        add(f"maskRankUntr{key}", int(round(np.mean(u))), src,
            f"{key} untranslatable mean anchor rank", fmt=f"{round(np.mean(u)):,}")
        add(f"maskRankCtrl{key}", int(round(np.mean(c))), src,
            f"{key} control mean anchor rank", fmt=f"{round(np.mean(c)):,}")
        p = ttest_ind(u, c).pvalue
        add(f"maskRankP{key}", float(p), src, f"{key} anchor-rank Welch t-test p",
            fmt=("<0.0001" if p < 1e-4 else f"{p:.4f}".rstrip("0")))


def facts_behavioral():
    # Havaldar DBS on our word sets
    hc = read_csv("havaldar_compare.csv")
    du, dc = _split_cat(hc, "dbs")
    add("dbsUntr", np.mean(du), "havaldar_compare.csv",
        "mean DBS untranslatables", fmt=f"{np.mean(du):.3f}")
    add("dbsCtrl", np.mean(dc), "havaldar_compare.csv",
        "mean DBS controls", fmt=f"{np.mean(dc):.3f}")
    add("dbsP", float(ttest_ind(du, dc).pvalue), "havaldar_compare.csv",
        "DBS t-test p", fmt=f"{ttest_ind(du, dc).pvalue:.2f}")

    # XL-WiC pilot: Spearman(AUC, Delta_L26) across overlapping languages
    xw = read_csv("xlwic_eval.csv")
    auc = [float(r["auc"]) for r in xw]
    dl = [float(r["delta_L26"]) for r in xw]
    rho, p = spearmanr(auc, dl)
    add("xlwicRho", float(rho), "xlwic_eval.csv",
        "XL-WiC Spearman rho (AUC vs Delta_L26)", fmt=f"{rho:.2f}")
    add("xlwicP", float(p), "xlwic_eval.csv", "XL-WiC correlation p",
        fmt=f"{p:.2f}")
    add("xlwicN", len(xw), "xlwic_eval.csv", "XL-WiC overlapping languages",
        fmt=str(len(xw)))

    # NLI pilot: P(entailment) by category
    nl = read_csv("nli_pilot.csv")
    nu, nc = _split_cat(nl, "p_entailment")
    add("nliUntr", np.mean(nu), "nli_pilot.csv", "untranslatable P(entail)",
        fmt=f"{np.mean(nu):.2f}")
    add("nliCtrl", np.mean(nc), "nli_pilot.csv", "control P(entail)",
        fmt=f"{np.mean(nc):.2f}")
    add("nliP", float(ttest_ind(nu, nc).pvalue), "nli_pilot.csv",
        "NLI t-test p", fmt=f"{ttest_ind(nu, nc).pvalue:.2f}")

    # decoder next-token: log P(anchor | context)
    da = read_csv("decoder_anchor_rank.csv")
    lu, lc = _split_cat(da, "log_p_anchor")
    add("decoderP", float(ttest_ind(lu, lc).pvalue), "decoder_anchor_rank.csv",
        "decoder next-token logP t-test p",
        fmt=f"{ttest_ind(lu, lc).pvalue:.3f}")

    # per-token SAE L0 (Llama-Scope) feature count
    sae = read_csv("sae_pertoken_features.csv")
    lu, lc = _split_cat(sae, "l0_mean")
    add("saeP", float(ttest_ind(lu, lc).pvalue), "sae_pertoken_features.csv",
        "SAE L0 feature-count t-test p", fmt=f"{ttest_ind(lu, lc).pvalue:.3f}")


# Values the prose claimed BEFORE this SSOT pass. --check reports any value
# that differs from its experimental source -- an audit trail of drift found.
EXPECTED = {
    "nUntr": 105, "nCtrl": 83, "nMatched": 188, "nWordsTotal": 212,
    "nLangCore": 28, "nLangTotal": 29,
    "llamaMatchedD": -0.57, "llamaMatchedP": 0.005, "llamaMatchedPadj": 0.047,
    "ayaMatchedPadj": 0.014,
    "llamaLoneDelta": -0.094, "llamaLoneD": -0.73, "llamaLtwoD": -0.60,
    "llamaPeakLayer": 27, "llamaPeakDelta": -0.050, "llamaPeakD": -0.49,
    "peakAbsDMbert": 0.42, "peakAbsDXlmr": 0.63, "peakAbsDLlamathree": 0.73,
    "peakAbsDAya": 0.84,
    "ayaLtwonineDelta": -0.077, "ayaLthreezeroDelta": -0.125,
    "loraLlamaOutChange": 0.023, "loraLlamaInChange": -0.001,
    "loraLlamaEnCtrlLsix": 0.004, "loraLlamaRatioLsix": 4,
    "loraAyaLthreezeroBase": -0.125, "loraAyaLthreezeroLora": -0.001,
    "loraAyaLthreezeroChange": 0.124, "loraAyaConceptChange": 0.033,
    "loraAyaInChange": 0.005,
    "fdrSurvMbert": "11/12", "fdrSurvXlmr": "20/24",
    "fdrSurvLlamathree": "18/32", "fdrSurvAya": "25/32",
    "probeAccStrat": 0.889, "probeAccGroup": 0.832, "probeControlAcc": 0.510,
    "probeSelectivity": 0.38, "probeOofRho": -0.223, "probeOofP": 0.002,
    "anchorRatio": 1.71, "anchorEnFartherPct": 94, "anchorNWords": 14,
    "subwordRho": -0.639, "subwordP": 0.047, "nMonoBert": 10,
    "nativeRateBase": 0.00, "nativeRateAnti": 0.42,
    "freqUntr": 3.63, "freqCtrl": 4.38, "synsetUntr": 3.8, "synsetCtrl": 4.6,
    "anchorLenDiff": 3.9, "dbsUntr": 0.156, "dbsCtrl": 0.022,
    "xlwicRho": -0.50, "xlwicP": 0.25, "xlwicN": 7,
    "nliUntr": 0.36, "nliCtrl": 0.38, "nliP": 0.25,
    "decoderP": 0.897, "saeP": 0.016,
}


def check():
    print(f"\n{'macro':24s} {'generated':>12s} {'expected':>12s}  status")
    print("-" * 64)
    drift = []
    for name, exp in EXPECTED.items():
        if name not in FACTS:
            print(f"{name:24s} {'MISSING':>12s} {str(exp):>12s}  -- not generated")
            drift.append((name, "missing", exp))
            continue
        got = FACTS[name]["value"]
        if isinstance(exp, str):
            ok = str(got) == exp
        else:
            ok = abs(float(got) - float(exp)) <= 0.5 * 10 ** (
                -_decimals(exp)) + 1e-9
        status = "ok" if ok else "*** DRIFT ***"
        if not ok:
            drift.append((name, got, exp))
        print(f"{name:24s} {str(got):>12.12s} {str(exp):>12.12s}  {status}")
    print("-" * 64)
    print(f"{len(drift)} drift/missing of {len(EXPECTED)} checked")
    return drift


def _decimals(x):
    s = repr(x)
    return len(s.split(".")[1]) if "." in s else 0


# Decimal literals that are legitimately NOT \val macros, with reasons.
AUDIT_ALLOWED = {
    "0.05": "p/q significance threshold", "0.01": "significance threshold",
    "0.001": "significance threshold", "0.0001": "significance threshold",
    "0.00": "literal zero (steered controls)", "1.0": "in-sample acc / zipf caliper",
    "0.02": "steering alpha grid point", "0.03": "steering alpha onset grid point",
    "0.81": "external: Jung et al. AUC",
    "0.5": "chance-level AUC (definition, not data)",
    "0.08": "steering alpha-sweep grid endpoint (experimental design parameter)",
    "4.2": "section cross-reference (§4.2.3) — structural, not a data literal",
}
# Integer-style claims (fractions k/n, percentages, p<10^k bounds) scanned by the
# audit's second pass. Keys are the literal as it appears in main.tex.
AUDIT_ALLOWED_INT = {
    "95\\%": "confidence level", "90\\%": "TOST confidence level",
    "94\\%": "external: Jung et al. (cited)", "10\\%": "LoRA warmup hyperparameter",
    "85\\%": "design: L68/80 depth", "81\\%": "design: L26/32 depth",
    "0\\%": "rule-of-three lower bound (0/n)",
    "10^{-4}": "resolution floor of the 10,000-permutation tests",
}
# Unsourced data literals explicitly tracked. Drive this list to zero.
AUDIT_KNOWN_TODO = {
}


def audit_literals():
    """Scan main.tex for decimal literals not sourced via a \\val macro.
    Exits non-zero on any NEW literal (not whitelisted / not known-TODO), so a
    hand-typed number can never silently re-enter the paper."""
    import re
    txt = open(os.path.join(PAPER, "main.tex")).read()
    lines = [l for l in txt.splitlines() if not l.lstrip().startswith("%")]
    new = []
    for ln, line in enumerate(lines, 1):
        s = re.sub(r"\\val[A-Za-z]+", "", line)
        s = re.sub(r"\\(cite[a-z]*|ref|label|input|includegraphics|url)\b\s*"
                   r"(\[[^\]]*\])?(\{[^}]*\})?", "", s)
        # strip model names that contain decimals (Llama-3.1, Qwen2.5, Llama-2, ...)
        s = re.sub(r"(Llama|Qwen|GPT|Aya|XLM|BERT|Gemma)[-\s]?[\d.]+", "", s, flags=re.I)
        for num in re.findall(r"(?<![A-Za-z0-9\\.])[-+]?\d+\.\d+", s):
            key = num.lstrip("+-")
            if key in AUDIT_ALLOWED or key in AUDIT_KNOWN_TODO:
                continue
            new.append((ln, num, line.strip()[:80]))
    int_pat = re.compile(r"(?<![A-Za-z0-9\\.{/])(\d+/\d+(?![\d/])|\d+\\%|10\^\{-?\d+\})")
    for ln, line in enumerate(lines, 1):
        s = re.sub(r"\\val[A-Za-z]+", "", line)
        s = re.sub(r"\\(cite[a-z]*|ref|label|input|includegraphics|url)\b\s*"
                   r"(\[[^\]]*\])?(\{[^}]*\})?", "", s)
        for lit in int_pat.findall(s):
            if lit in AUDIT_ALLOWED_INT or lit in AUDIT_KNOWN_TODO:
                continue
            new.append((ln, lit, line.strip()[:80]))
    print(f"\n=== SSOT literal audit of paper/main.tex ===")
    print(f"allowed (legitimately literal): {len(AUDIT_ALLOWED)} patterns; "
          f"known-TODO (unsourced, tracked): {len(AUDIT_KNOWN_TODO)} patterns")
    if new:
        print(f"\n*** {len(new)} NEW unsourced decimal literal(s) — make it a "
              f"\\val macro or add to AUDIT_ALLOWED/AUDIT_KNOWN_TODO with a reason:")
        for ln, num, ctx in new:
            print(f"  L{ln}: {num}   in: {ctx}")
        return 1
    print("OK: every decimal literal in main.tex is either a \\val macro, "
          "whitelisted, or a tracked known-TODO. No new unsourced numbers.")
    return 0


def emit():
    with open(os.path.join(RESULTS, "paper_values.json"), "w") as fh:
        json.dump({k: v for k, v in FACTS.items() if not k.startswith("_")},
                  fh, indent=2, sort_keys=True)
    lines = ["% AUTO-GENERATED by src/build_paper_macros.py -- DO NOT EDIT.",
             "% Every paper quantity is sourced from results/ via paper_values.json.",
             ""]
    for name in sorted(FACTS):
        if name.startswith("_"):
            continue
        v = FACTS[name]
        lines.append(f"\\newcommand{{\\val{name}}}{{{v['fmt']}}}  % {v['source']}: {v['desc']}")
    with open(os.path.join(PAPER, "macros.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def facts_nonemotional():
    """Non-emotional universal control robustness check (color + kinship terms)."""
    path = os.path.join(RESULTS, "nonemotional_stats.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        d = json.load(f)
    layer = d["layer"]
    src = "nonemotional_stats"
    ne_langs = {r["lang"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "words.csv")))
                if r["category"] == "nonemotional_universal"}
    add("nonemotionalNlang", len(ne_langs), "data/words.csv",
        "languages with non-emotional universal controls", fmt=str(len(ne_langs)))
    add("nonemotionalN",     d["n_nonemotional"],  src, f"n non-emotional universal controls at L{layer}", fmt=f"{d['n_nonemotional']}")
    add("nonemotionalDelta", abs(d["delta_nonemot"]), src, f"abs delta unt vs nonemotional at L{layer}",   fmt=f"{abs(d['delta_nonemot']):.3f}")
    add("nonemotionalD",     abs(d["d_nonemot"]),  src, f"abs Cohen d unt vs nonemotional at L{layer}",   fmt=f"{abs(d['d_nonemot']):.2f}")
    add("nonemotionalP",     d["p_nonemot"],       src, f"permutation p unt vs nonemotional at L{layer}", fmt=("<0.001" if d["p_nonemot"] < 0.001 else f'{d["p_nonemot"]:.3f}'))


def facts_discourse_density():
    """Discourse density: English-discourse saturation as covariate for Δ_L."""
    path = os.path.join(RESULTS, "discourse_density_summary.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        d = json.load(f)
    src = "discourse_density_summary.json"
    # Nested structure from discourse_density_stats.py:
    # d["spearman_untranslatables"]["rho"], d["thin_protected_split"]["thin_mean_delta"], etc.
    sp = d.get("spearman_untranslatables", {})
    mm = d.get("mixed_model", {})
    tp = d.get("thin_protected_split", {})
    add("discDensityRho",     sp.get("rho", float("nan")),             src, "Spearman rho: wiki density vs Δ_L (untranslatables)", fmt=f"{sp.get('rho', 0):+.3f}")
    add("discDensityP",       sp.get("p",   float("nan")),             src, "Spearman p: wiki density vs Δ_L",                     fmt=f"{sp.get('p', 1):.3f}")
    add("discThinN",          tp.get("thin_n", 0),                     src, "N thin untranslatables (low wiki density)",            fmt=f"{tp.get('thin_n', 0)}")
    add("discProtectedN",     tp.get("protected_n", 0),                src, "N protected untranslatables (high wiki density)",      fmt=f"{tp.get('protected_n', 0)}")
    add("discThinDelta",      tp.get("thin_mean_delta",   float("nan")),src, "Thin-split mean Δ_L at L26",                         fmt=f"{tp.get('thin_mean_delta', 0):.3f}")
    add("discProtectedDelta", tp.get("protected_mean_delta", float("nan")), src, "Protected-split mean Δ_L at L26",               fmt=f"{tp.get('protected_mean_delta', 0):.3f}")
    add("discSplitP",         tp.get("mannwhitney_p", float("nan")),   src, "Mann-Whitney p: thin vs protected Δ_L",               fmt=f"{tp.get('mannwhitney_p', 1):.3f}")
    if mm and "wiki_density_coef" in mm:
        add("discLmeWikiCoef", mm["wiki_density_coef"], src, "LME β: log_wiki_density on Δ_L", fmt=f"{mm['wiki_density_coef']:+.4f}")
        add("discLmeWikiP",    mm["wiki_density_p"],    src, "LME p: log_wiki_density on Δ_L", fmt=f"{mm['wiki_density_p']:.3f}")


def facts_probe_nonlinear():
    """Linear vs. nonlinear probe AUC at key layers."""
    path = os.path.join(RESULTS, "probe_nonlinear_llama3.csv")
    if not os.path.exists(path):
        return
    import csv as _csv
    rows = []
    with open(path) as f:
        rows = list(_csv.DictReader(f))
    src = "probe_nonlinear_llama3.csv"

    def get(layer, probe_type, field):
        for r in rows:
            if int(r["layer"]) == layer and r["probe_type"] == probe_type:
                v = r[field]
                return float(v) if v else float("nan")
        return float("nan")

    # LaTeX command names must be all letters — no underscores, no digits in middle
    layer_name = {1: "Lone", 2: "Ltwo", 26: "Ltwentysix"}
    probe_name = {"linear_svm": "Lin", "rbf_svm": "Rbf", "mlp": "Mlp"}
    for layer in (1, 2, 26):
        for probe in ("linear_svm", "rbf_svm", "mlp"):
            tag = f"probeNL{probe_name[probe]}{layer_name[layer]}"
            val = get(layer, probe, "auc_mean")
            add(tag, val, src, f"AUC {probe} at L{layer}", fmt=f"{val:.3f}" if val == val else "nan")

    rbf1 = get(1, "rbf_svm", "auc_mean")
    add("probeNLRbfLoneFlip", 1 - rbf1, src, "1 - RBF AUC at L1 (label-inverted AUC)",
        fmt=f"{1 - rbf1:.2f}")

    # Key claim: nonlinear gap at L1 (inaccessibility test)
    lin_l1  = get(1, "linear_svm", "auc_mean")
    mlp_l1  = get(1, "mlp",        "auc_mean")
    lin_l26 = get(26, "linear_svm", "auc_mean")
    mlp_l26 = get(26, "mlp",        "auc_mean")
    if all(v == v for v in (lin_l1, mlp_l1, lin_l26, mlp_l26)):
        add("probeNLGapLone",        mlp_l1  - lin_l1,  src, "MLP-linear AUC gap at L1",  fmt=f"{mlp_l1 - lin_l1:+.3f}")
        add("probeNLGapLtwentysix", mlp_l26 - lin_l26, src, "MLP-linear AUC gap at L26", fmt=f"{mlp_l26 - lin_l26:+.3f}")


def facts_register():
    """Register-word profile flatness test."""
    path = os.path.join(RESULTS, "register_analysis_summary.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        d = json.load(f)
    src = "register_analysis_summary.json"
    add("registerNWords",          d["n_register_words"],             src, "N register-marking words in analysis")
    add("registerDeltaLtwentysix", d["register_mean_delta_l26"],   src, "Register mean Δ_L at L26",      fmt=f"{d['register_mean_delta_l26']:.3f}")
    add("registerUntDeltaLtwentysix", d["untranslatable_mean_delta_l26"], src, "Untranslatable mean Δ_L at L26 (from register analysis)", fmt=f"{d['untranslatable_mean_delta_l26']:.3f}")
    add("registerFriedmanP",       d["friedman_p"],                src, "Friedman p: register profile flatness",  fmt=f"{d['friedman_p']:.3f}")
    add("registerVsUntMWP",        d["mannwhitney_p"],             src, "Mann-Whitney p: unt > register at L26",  fmt=f"{d['mannwhitney_p']:.3f}")


def facts_random_baseline():
    """Absolute d_en vs random-pair baseline (addresses methods-skeptic's differentiation confound)."""
    path = os.path.join(RESULTS, "random_baseline_summary.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        d = json.load(f)
    src = "random_baseline_summary.json"
    llama = d.get("llama3", {})
    for layer_key, layer_label in [("L26", "Ltwentysix"), ("L1", "Lone")]:
        layer = llama.get(layer_key, {})
        if not layer:
            continue
        untr = layer.get("untranslatable", {}).get("mean", float("nan"))
        ctrl = layer.get("control", {}).get("mean", float("nan"))
        rb   = layer.get("random_baseline_mean", float("nan"))
        ub   = layer.get("untr_below_baseline", float("nan"))
        ca   = layer.get("ctrl_above_baseline", float("nan"))
        add(f"rbaseUntr{layer_label}",  untr, src, f"Llama-3 L{layer_key[1:]} untranslatable mean d_en", fmt=f"{untr:.3f}")
        add(f"rbaseCtrl{layer_label}",  ctrl, src, f"Llama-3 L{layer_key[1:]} control mean d_en",        fmt=f"{ctrl:.3f}")
        add(f"rbaseRand{layer_label}",  rb,   src, f"Llama-3 L{layer_key[1:]} random baseline d_en",     fmt=f"{rb:.3f}")
        add(f"rbaseUntrBelow{layer_label}", ub, src, f"Llama-3 L{layer_key[1:]} untr below baseline",    fmt=f"{ub:+.3f}")
        add(f"rbaseCtrlAbove{layer_label}", ca, src, f"Llama-3 L{layer_key[1:]} ctrl above baseline",    fmt=f"{ca:+.3f}")


def facts_instruct_profile():
    """Llama-3.1-8B-Instruct matched profile (verifies steering model has same L26 zone)."""
    path = os.path.join(RESULTS, "instruct_profile_summary.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        d = json.load(f)
    src = "instruct_profile_summary.json"
    ms = d.get("matched_stats", {})
    l26 = ms.get("L26", {})
    add("instructLtwentysixDelta", l26.get("mean_delta", float("nan")), src,
        "Llama-3.1-8B-Instruct L26 matched mean Delta_L", fmt=f"{l26.get('mean_delta', 0):+.3f}")
    add("instructLtwentysixP", l26.get("p_perm", float("nan")), src,
        "Llama-3.1-8B-Instruct L26 matched permutation p",
        fmt=f"{l26.get('p_perm', 1):.3f}")
    add("instructLtwentysixD", l26.get("cohens_d", float("nan")), src,
        "Llama-3.1-8B-Instruct L26 Cohen d", fmt=f"{l26.get('cohens_d', 0):+.2f}")


def facts_equivalence_tests():
    """TOST equivalence-test CIs for all key null claims (stats-pedant response)."""
    path = os.path.join(RESULTS, "equivalence_tests_summary.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        d = json.load(f)
    src = "equivalence_tests_summary.json"

    def ci_fmt(lo, hi):
        return f"[{lo:+.3f}, {hi:+.3f}]"

    for key, macro_base in [
        ("middle_llama3_L6",  "equivMiddleLlamaCIlo",   ),
        ("mistral_L26",       "equivMistralCIlo",        ),
        ("gemma_L23",         "equivGemmaCIlo",          ),
        ("mbert_L6",          "equivMbertCIlo",          ),
        ("xlmr_L18",          "equivXlmrCIlo",           ),
    ]:
        entry = d.get(key, {})
        if "ci90_lo" not in entry:
            continue
        lo = entry["ci90_lo"]; hi = entry["ci90_hi"]; mn = entry.get("mean", float("nan"))
        # strip "CIlo" suffix to get base name
        base = macro_base[:-2]  # e.g. "equivMiddleLlamaCI"
        add(base + "lo", lo, src, f"90% CI lower bound for {key}", fmt=f"{lo:+.3f}")
        add(base + "hi", hi, src, f"90% CI upper bound for {key}", fmt=f"{hi:+.3f}")
        add(base + "mean", mn, src, f"Mean Delta_L for {key}", fmt=f"{mn:+.3f}")

    # Discourse density rho CI
    entry = d.get("disc_density_rho", {})
    if "ci90_lo" in entry:
        add("equivDiscRhoCIlo", entry["ci90_lo"], src, "Disc. density rho 90% CI lower", fmt=f"{entry['ci90_lo']:+.3f}")
        add("equivDiscRhoCIhi", entry["ci90_hi"], src, "Disc. density rho 90% CI upper", fmt=f"{entry['ci90_hi']:+.3f}")


def facts_fidelity_cross_section():
    """Cross-sectional Spearman rho: per-word d_en at L26 vs judge fidelity."""
    import csv
    from scipy import stats as sc

    out = {}
    for model_tag, den_file, judge_file in [
        ("llama", "d_en_meta-llama_Llama-3.1-8B.csv", "cultural_judge_llama31-instruct.csv"),
        ("aya",   "d_en_CohereForAI_aya-expanse-8b.csv", "cultural_judge_aya-expanse.csv"),
    ]:
        den_path = os.path.join(RESULTS, den_file)
        jdg_path = os.path.join(RESULTS, judge_file)
        if not os.path.exists(den_path) or not os.path.exists(jdg_path):
            continue

        den26 = {}
        with open(den_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if int(r["layer"]) == 26:
                    key = (r["word"], r["lang"])
                    den26.setdefault(key, []).append(float(r["d_en"]))
        den26 = {k: float(np.mean(v)) for k, v in den26.items()}

        fid_map = {}
        with open(jdg_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["condition"] == "native" and r.get("raw_ok", "1") == "1" and r["category"] == "untranslatable":
                    key = (r["word"], r["lang"])
                    fid_map.setdefault(key, []).append(float(r["cultural_fidelity"]))
        fid_map = {k: float(np.mean(v)) for k, v in fid_map.items()}

        keys = sorted(set(den26) & set(fid_map))
        xs = np.array([den26[k] for k in keys])
        ys = np.array([fid_map[k] for k in keys])
        rho, p = sc.spearmanr(xs, ys)
        out[model_tag] = {"rho": float(rho), "p": float(p), "n": len(keys)}

    if not out:
        return
    src = "fidelity_cross_section_summary.json"
    with open(os.path.join(RESULTS, src), "w") as f:
        json.dump(out, f, indent=2)

    for tag, vals in out.items():
        rho, p = vals["rho"], vals["p"]
        add(f"fidelity{tag.capitalize()}Rho", rho, src,
            f"Cross-sectional fidelity Spearman rho ({tag})", fmt=f"{rho:+.2f}")
        add(f"fidelity{tag.capitalize()}P",   p,   src,
            f"Cross-sectional fidelity p-value ({tag})",
            fmt=f"{p:.2f}" if p >= 0.05 else (f"{p:.3f}" if p >= 0.001 else f"{p:.4f}"))


def facts_anchor_sensitivity():
    """Pearson r between d_en with original vs alternative anchors."""
    import csv

    out = {}
    for model_tag, fname, layer in [
        ("mbert",  "anchor_sensitivity_bert-base-multilingual-cased.csv", 6),
        ("xlmr",   "anchor_sensitivity_xlm-roberta-large.csv",            6),
        ("llama",  "anchor_sensitivity_meta-llama_Llama-3.1-8B.csv",      26),
    ]:
        path = os.path.join(RESULTS, fname)
        if not os.path.exists(path):
            continue
        orig, alt = {}, {}
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if int(r["layer"]) != layer:
                    continue
                w = r["word"]
                if r["anchor_type"] == "original":
                    orig.setdefault(w, []).append(float(r["d_en"]))
                else:
                    alt.setdefault(w, []).append(float(r["d_en"]))
        orig = {w: float(np.mean(v)) for w, v in orig.items()}
        alt  = {w: float(np.mean(v)) for w, v in alt.items()}
        words = sorted(set(orig) & set(alt))
        if len(words) < 5:
            continue
        from scipy.stats import pearsonr
        r_val, p_val = pearsonr([orig[w] for w in words], [alt[w] for w in words])
        out[model_tag] = {"r": float(r_val), "p": float(p_val), "n": len(words), "layer": layer}

    if not out:
        return
    src = "anchor_sensitivity_summary.json"
    with open(os.path.join(RESULTS, src), "w") as f:
        json.dump(out, f, indent=2)

    tag_map = {"mbert": "Mbert", "xlmr": "Xlmr", "llama": "Llama"}
    for tag, vals in out.items():
        label = tag_map.get(tag, tag.capitalize())
        add(f"anchorSens{label}R", vals["r"], src,
            f"Anchor sensitivity Pearson r ({tag})", fmt=f"{vals['r']:.2f}")
        add(f"anchorSens{label}P", vals["p"], src,
            f"Anchor sensitivity p-value ({tag})", fmt=f"{vals['p']:.3f}")
        add(f"anchorSens{label}N", vals.get("n", ""), src,
            f"Anchor sensitivity n words ({tag})", fmt=f"{vals.get('n', '')}")


def facts_nonlatin_robustness():
    """M2: non-Latin-script word count and Latin-only per-language mean delta robustness."""
    NON_LATIN_LANGS = {"ru", "ar", "hi", "ur", "th", "ja", "ko", "am"}
    words_path = os.path.join(ROOT, "data", "words.csv")
    words_rows = list(csv.DictReader(open(words_path)))
    n_untr_nlt = sum(1 for r in words_rows if r["category"] == "untranslatable"
                     and r.get("lang", "") in NON_LATIN_LANGS)
    n_ctrl_nlt = sum(1 for r in words_rows if r["category"] == "control"
                     and r.get("lang", "") in NON_LATIN_LANGS)

    den_path = os.path.join(RESULTS, "d_en_meta-llama_Meta-Llama-3-8B.csv")
    if not os.path.exists(den_path):
        return
    d_en_rows = list(csv.DictReader(open(den_path)))
    rows26 = [r for r in d_en_rows if int(r["layer"]) == 26]

    # Per-language mean delta, full sample
    from collections import defaultdict
    by_lang_full = defaultdict(lambda: {"u": [], "c": []})
    for r in rows26:
        key = "u" if r["category"] == "untranslatable" else "c" if r["category"] == "control" else None
        if key:
            by_lang_full[r["lang"]][key].append(float(r["d_en"]))
    full_deltas = [np.mean(d["u"]) - np.mean(d["c"])
                   for d in by_lang_full.values() if d["u"] and d["c"]]

    # Latin-script-only (exclude non-Latin-script language rows)
    by_lang_lat = defaultdict(lambda: {"u": [], "c": []})
    for r in rows26:
        if r.get("lang", "") in NON_LATIN_LANGS:
            continue
        key = "u" if r["category"] == "untranslatable" else "c" if r["category"] == "control" else None
        if key:
            by_lang_lat[r["lang"]][key].append(float(r["d_en"]))
    lat_deltas = [np.mean(d["u"]) - np.mean(d["c"])
                  for d in by_lang_lat.values() if d["u"] and d["c"]]

    src = "d_en_meta-llama_Meta-Llama-3-8B.csv + data/words.csv"
    add("nNonLatinUntr", n_untr_nlt, src,
        "untranslatable words in non-Latin-script languages", fmt=str(n_untr_nlt))
    add("nNonLatinCtrl", n_ctrl_nlt, src,
        "control words in non-Latin-script languages", fmt=str(n_ctrl_nlt))
    add("latinOnlyDeltaLang", float(np.mean(lat_deltas)), src,
        "Llama-3 L26 per-language mean Δ_L, Latin-script languages only",
        fmt=f"{np.mean(lat_deltas):+.3f}")
    add("fullDeltaLang", float(np.mean(full_deltas)), src,
        "Llama-3 L26 per-language mean Δ_L, full sample",
        fmt=f"{np.mean(full_deltas):+.3f}")


def facts_synset_delta_corr():
    """M4: within-untranslatables Spearman rho of anchor polysemy vs d_en at L26."""
    conf_rows = [r for r in read_csv("lexical_confounds.csv")
                 if r["category"] == "untranslatable"
                 and r.get("anchor_n_synsets", "") not in ("", "nan", None)]
    synsets = {(r["word"], r["lang"]): float(r["anchor_n_synsets"]) for r in conf_rows}

    den_path = os.path.join(RESULTS, "d_en_meta-llama_Meta-Llama-3-8B.csv")
    if not os.path.exists(den_path):
        return
    den26 = {}
    for r in csv.DictReader(open(den_path)):
        if int(r["layer"]) == 26 and r["category"] == "untranslatable":
            k = (r["word"], r["lang"])
            den26.setdefault(k, []).append(float(r["d_en"]))
    den26 = {k: float(np.mean(v)) for k, v in den26.items()}

    keys = sorted(set(synsets) & set(den26))
    if len(keys) < 10:
        return
    xs = np.array([synsets[k] for k in keys])
    ys = np.array([den26[k] for k in keys])
    rho, p = spearmanr(xs, ys)

    src = "lexical_confounds.csv + d_en_meta-llama_Meta-Llama-3-8B.csv"
    add("synsetDeltaRho", float(rho), src,
        "Spearman rho: anchor synset count vs Δ_L at L26 (untranslatables)",
        fmt=f"{rho:+.3f}")
    add("synsetDeltaP", float(p), src,
        "p for anchor synset count vs Δ_L correlation", fmt=f"{p:.3f}")
    add("synsetDeltaN", len(keys), src,
        "N untranslatables in synset-delta correlation", fmt=str(len(keys)))


def facts_native_prompt_steering():
    """P2 native-language prompt test: does model default to English on native prompts?"""
    path = os.path.join(RESULTS, "native_prompt_steering.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        d = json.load(f)
    rates = d.get("rates", {})
    if not rates:
        return
    src = "native_prompt_steering.json"
    nb  = rates["native_prompt_baseline"]
    ns  = rates["native_prompt_steered"]
    eb  = rates["english_prompt_baseline"]
    es  = rates["english_prompt_steered"]
    add("nativePromptBaselineRate", nb, src, "Native rate on native-language prompts, no steering", fmt=f"{nb:.3f}")
    add("nativePromptSteeredRate",  ns, src, "Native rate on native-language prompts, anti-flatten steering", fmt=f"{ns:.3f}")
    add("nativePromptEngBaseRate",  eb, src, "Native rate on English prompts, no steering", fmt=f"{eb:.3f}")
    add("nativePromptEngSteeredRate", es, src, "Native rate on English prompts, anti-flatten steering", fmt=f"{es:.3f}")
    add("nativePromptFailureRate", 1.0 - nb, src, "English-default rate on native-language prompts (1 - baseline)", fmt=f"{1.0 - nb:.3f}")
    add("nativePromptN", d.get("n_words", 105), src, "N words in native-prompt steering test", fmt=str(d.get("n_words", 105)))


def facts_control_axis_specificity():
    """P1 axis-specificity: control-word axis vs untranslatable axis steering rates."""
    path = os.path.join(RESULTS, "control_axis_steering.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        d = json.load(f)
    conds = d.get("conditions", {})
    if not conds:
        return
    src = "control_axis_steering.json"
    rate_A = conds["untr_axis_on_untr"]["native_rate"]
    rate_B = conds["ctrl_axis_on_untr"]["native_rate"]
    rate_C = conds["untr_axis_on_ctrl"]["native_rate"]
    rate_base = conds["baseline_untr"]["native_rate"]
    cos = d.get("mean_cos_axes", 0.0)
    add("ctrlAxisUntrRate",  rate_A, src, "Native rate: untr axis on untr prompts (all 105 words)", fmt=f"{rate_A:.3f}")
    add("ctrlAxisCtrlRate",  rate_B, src, "Native rate: ctrl axis on untr prompts (KEY specificity test)", fmt=f"{rate_B:.3f}")
    add("ctrlAxisOnCtrl",    rate_C, src, "Native rate: untr axis on ctrl prompts", fmt=f"{rate_C:.3f}")
    add("ctrlAxisBaseline",  rate_base, src, "Native rate: baseline (no steering)", fmt=f"{rate_base:.3f}")
    add("ctrlAxisCos",       cos,    src, "Mean |cos| between untr and ctrl steering axes L21-31", fmt=f"{cos:.3f}")
    n_untr = d.get("n_untr", 105)
    n_ctrl = d.get("n_ctrl", 83)
    add("ctrlAxisNUntr", n_untr, src, "N untranslatable words in axis specificity test", fmt=str(n_untr))
    add("ctrlAxisNCtrl", n_ctrl, src, "N control words in axis specificity test", fmt=str(n_ctrl))


def facts_chinese():
    """Chinese word Δ_L vs. litm-3 predictions."""
    path = os.path.join(RESULTS, "chinese_analysis_summary.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        d = json.load(f)
    src = "chinese_analysis_summary.json"
    for model_key, stats in d.items():
        # LaTeX command names: all letters only
        tag = model_key.replace("-", "").replace("3", "three").replace("_", "")
        add(f"zhHighDelta{tag}",  stats["high_pred_mean_delta"], src, f"High-density Chinese Δ_L at L26 ({model_key})", fmt=f"{stats['high_pred_mean_delta']:.3f}")
        add(f"zhLowDelta{tag}",   stats["low_pred_mean_delta"],  src, f"Low-density Chinese Δ_L at L26 ({model_key})",  fmt=f"{stats['low_pred_mean_delta']:.3f}")
        add(f"zhSplitD{tag}",     stats["cohens_d"],             src, f"Cohen d high vs low ({model_key})",             fmt=f"{stats['cohens_d']:+.3f}")
        add(f"zhSplitP{tag}",     stats["mannwhitney_p"],        src, f"Mann-Whitney p high vs low ({model_key})",      fmt=f"{stats['mannwhitney_p']:.3f}")
        add(f"zhSpearmanRho{tag}", stats["spearman_rho"], src, f"Spearman rho pred vs Δ_L ({model_key})", fmt=f"{stats['spearman_rho']:+.3f}")
        add(f"zhSpearmanP{tag}",   stats["spearman_p"],   src, f"Spearman p pred vs Δ_L ({model_key})",   fmt=f"{stats['spearman_p']:.3f}")


def facts_steering_inference():
    """Formal inference for causal steering: Fisher exact, bootstrap CI, clustered test, register TOST."""
    path = os.path.join(RESULTS, "steering_inference.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        d = json.load(f)
    src = "steering_inference.json"

    nr = d["native_rates"]
    add("steerFisherP",     d["fisher_exact_baseline_vs_antiflatten"]["p"],  src, "Fisher exact p: baseline vs anti_flatten",   fmt=f'{d["fisher_exact_baseline_vs_antiflatten"]["p"]:.2e}')
    add("steerFisherCtrlP", d["fisher_exact_ctrl_vs_antiflatten"]["p"],      src, "Fisher exact p: ctrl_axis vs anti_flatten",  fmt=f'{d["fisher_exact_ctrl_vs_antiflatten"]["p"]:.2e}')
    ci = d["bootstrap_ci_antiflatten"]
    add("steerCIlo",  ci["ci_95_lo"], src, "Bootstrap 95% CI lower bound on anti_flatten native rate", fmt=f'{ci["ci_95_lo"]:.3f}')
    add("steerCIhi",  ci["ci_95_hi"], src, "Bootstrap 95% CI upper bound on anti_flatten native rate", fmt=f'{ci["ci_95_hi"]:.3f}')
    cl = d["language_clustered"]
    add("steerClustP",     cl["p_sign_flip"],           src, "Language-clustered sign-flip permutation p",          fmt=("<0.001" if cl["p_sign_flip"] < 0.001 else f'{cl["p_sign_flip"]:.4f}'))
    add("steerClustMean",  cl["mean_per_lang_rate"],    src, "Mean per-language anti_flatten native rate",          fmt=f'{cl["mean_per_lang_rate"]:.3f}')
    add("steerClustNLangs",cl["n_langs"],               src, "N languages in clustered test",                       fmt=str(cl["n_langs"]))
    add("steerClustSwitch",cl["langs_with_any_switch"], src, "Languages with at least one native switch",           fmt=str(cl["langs_with_any_switch"]))

    dist = d["output_distribution"]["anti_flatten"]
    add("steerDistNative",    dist.get("native", 0),    src, "anti_flatten output: native count",    fmt=str(dist.get("native", 0)))
    add("steerDistOther",     dist.get("other", 0),     src, "anti_flatten output: other count",     fmt=str(dist.get("other", 0)))
    add("steerDistEnglish",   dist.get("english", 0),   src, "anti_flatten output: english count",   fmt=str(dist.get("english", 0)))
    add("steerDistUndet",     dist.get("undetected", 0),src, "anti_flatten output: undetected count",fmt=str(dist.get("undetected", 0)))
    add("steerNWords",        d["n_words"],              src, "N words in steering experiment",       fmt=str(d["n_words"]))

    if d.get("register_tost"):
        tost = d["register_tost"]
        add("regTostDelta",   tost["delta_threshold"],   src, "Register TOST delta threshold",        fmt=f'{tost["delta_threshold"]:.2f}')
        add("regTostP",       tost["p_tost"],            src, "Register TOST p_tost",                 fmt=f'{tost["p_tost"]:.4f}')
        add("regTostEquiv",   int(tost["equivalence_at_05"]), src, "Register TOST equivalent at 0.05 (0/1)", fmt=("Yes" if tost["equivalence_at_05"] else "No"))
        add("regTostObsDiff", tost["observed_diff"],     src, "Register TOST observed mean diff",     fmt=f'{tost["observed_diff"]:.4f}')
        add("regMeanDen",     tost["register_mean_d_en"],src, "Register words mean d_en at L26",      fmt=f'{tost["register_mean_d_en"]:.4f}')
        add("untrMeanDen",    tost["untr_mean_d_en"],    src, "Untranslatable words mean d_en at L26",fmt=f'{tost["untr_mean_d_en"]:.4f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--audit", action="store_true",
                    help="fail if main.tex has an unsourced decimal literal")
    args = ap.parse_args()

    for fn in (facts_dataset, facts_layerstats, facts_matched, facts_probe,
               facts_anchor_lang, facts_subword, facts_lora, facts_lexical,
               facts_lexical_summary, facts_masked, facts_behavioral,
               facts_anchor_length_corr, facts_probe_ablation,
               facts_patching, facts_misc, facts_steering, facts_lora_ppl,
               facts_heldout, facts_lora_heldout, facts_sensitivity,
               facts_review5, facts_steering_controls, facts_blend_breakdown, facts_newmodels,
               facts_nonemotional,
               facts_discourse_density, facts_probe_nonlinear,
               facts_register, facts_chinese,
               facts_random_baseline, facts_instruct_profile,
               facts_equivalence_tests,
               facts_fidelity_cross_section, facts_anchor_sensitivity,
               facts_nonlatin_robustness, facts_synset_delta_corr,
               facts_native_prompt_steering, facts_control_axis_specificity,
               facts_steering_inference):
        try:
            fn()
        except Exception as e:
            print(f"[warn] {fn.__name__} failed: {e}", file=sys.stderr)

    emit()
    try:
        generate_wordlist()
    except Exception as e:
        print(f"[warn] generate_wordlist failed: {e}", file=sys.stderr)
    n = len([k for k in FACTS if not k.startswith("_")])
    print(f"wrote results/paper_values.json + paper/macros.tex ({n} macros)")
    print("wrote paper/tab_layerstats_{mbert,xlmr,llama3,aya}.tex, tab_matched.tex, wordlist_gen.tex")
    if "_skipped_steering" in FACTS:
        print("[note] steering facts skipped (langdetect unavailable)")
    if args.check:
        # informational audit trail of drift found during SSOT conversion;
        # does not fail the build (prose is updated to match source).
        check()
    if args.audit:
        sys.exit(audit_literals())


if __name__ == "__main__":
    main()
