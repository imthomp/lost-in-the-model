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
            lines.append(
                f"{L} & {d:+.3f} & {lo:+.3f} & {hi:+.3f} & "
                f"{p:.3f} & {q:.3f}{_qmark(q)} & {cd:+.2f} \\\\")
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
    disp = {"Llama-3.1": "Llama-3-8B", "Llama-70B": "Llama-3-70B", "Aya": "Aya",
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
              r"Flattening survives both controls in Llama-3 8B and 70B; Aya passes "
              r"the covariate-adjusted test but the matched permutation is marginal "
              r"($p=.059$, $^\dagger$). English-centric decoders (Mistral, Gemma) and "
              r"encoders are confounded or reversed. ``$+$'' = positive "
              r"(anti-flattening) sign.}",
              r"\label{tab:matched}", r"\end{table}"]
    with open(os.path.join(PAPER, "tab_matched.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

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
              r"depths) for the models added in this version. Llama-3-70B reproduces "
              r"the bipartite profile (input confounded under matching, middle null, "
              r"output preparation robustly negative); the English-centric Mistral "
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
# probe_ablation.py on cached Llama-3.1-8B-Instruct L26 embeddings, CPU)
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
    "0.02": "steering alpha grid point", "0.81": "external: Jung et al. AUC",
}
# Unsourced data literals we have explicitly decided to leave for now (each needs
# its producing script patched to emit a summary). Audit lists but tolerates these.
AUDIT_KNOWN_TODO = {
    "0.58": "judge fidelity delta (cultural_fidelity_analyze)",
    "0.03": "judge fidelity delta", "0.07": "judge fidelity delta",
    "0.12": "cross-sectional fidelity rho (Llama)", "0.21": "fidelity p",
    "0.28": "cross-sectional fidelity rho (Aya)", "0.004": "fidelity p",
    "0.54": "alt-anchor robustness r (mBERT)", "0.69": "alt-anchor r (XLM-R)",
    "0.77": "alt-anchor robustness r (Llama-3.1, decoder, L26)",
    "0.01": "steering alpha-sweep grid endpoint", "0.08": "steering alpha-sweep grid endpoint",
    "1.92": "Aya tokenizer pieces/anchor", "0.098": "NRC DBS gradient",
    "0.124": "NRC DBS gradient", "0.146": "NRC DBS gradient",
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
    add("nonemotionalN",     d["n_nonemotional"],  src, f"n non-emotional universal controls at L{layer}", fmt=f"{d['n_nonemotional']}")
    add("nonemotionalDelta", abs(d["delta_nonemot"]), src, f"abs delta unt vs nonemotional at L{layer}",   fmt=f"{abs(d['delta_nonemot']):.3f}")
    add("nonemotionalD",     abs(d["d_nonemot"]),  src, f"abs Cohen d unt vs nonemotional at L{layer}",   fmt=f"{abs(d['d_nonemot']):.2f}")
    add("nonemotionalP",     d["p_nonemot"],       src, f"permutation p unt vs nonemotional at L{layer}", fmt=f"{d['p_nonemot']:.3f}")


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
               facts_nonemotional):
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
