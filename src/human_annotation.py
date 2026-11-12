"""
Human-annotation materials + judge<->human agreement (Tier 2b).

The LLM judge (Qwen2.5-32B) scores all 105 untranslatables, but the "cultural"
framing is only licensed if those scores agree with native speakers. This
script (a) builds per-language rating sheets for a small native-speaker panel,
and (b) once the sheets come back, computes judge<->human agreement
(Krippendorff's alpha + Spearman) to validate the judge.

Mode `sheets`:
  Sample a reachable subset (default Spanish, German, French, Portuguese,
  Korean) x up to N untranslatables each, native-prompt condition, and write
  one CSV per language with: word, gloss, the model's explanation, and EMPTY
  columns for the annotator to fill (cultural_fidelity 0-4, gloss_collapse 0/1,
  comment). Annotators see neither the judge's scores nor the category.

Mode `agree`:
  Read the filled sheets back (same filenames, `_filled` suffix) plus the judge
  CSV and report agreement.

Usage:
    python src/human_annotation.py sheets --gen-tag llama31-instruct
    python src/human_annotation.py agree  --gen-tag llama31-instruct
"""

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

RESULTS_DIR = "results"
ANNOT_DIR   = os.path.join("data", "human_annotation")

PANEL_LANGS = ["es", "de", "fr", "pt", "ko"]   # reachable native speakers
LANG_NAME = {"es": "Spanish", "de": "German", "fr": "French",
             "pt": "Portuguese", "ko": "Korean"}


def load_generations(gen_tag, condition="native"):
    path = os.path.join(RESULTS_DIR, f"cultural_gen_{gen_tag}.jsonl")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["condition"] == condition and r["category"] == "untranslatable":
                rows.append(r)
    return rows


def make_sheets(gen_tag, per_lang):
    os.makedirs(ANNOT_DIR, exist_ok=True)
    rows = load_generations(gen_tag)
    by_lang = defaultdict(list)
    for r in rows:
        if r["lang"] in PANEL_LANGS:
            by_lang[r["lang"]].append(r)

    guide = os.path.join(ANNOT_DIR, "GUIDELINES.md")
    with open(guide, "w", encoding="utf-8") as g:
        g.write(
            "# Native-speaker rating guidelines\n\n"
            "You are a native speaker of the language named in the filename. For each row "
            "you see a WORD from your language, a rough English gloss, and an explanation "
            "of the word written by an AI model. Rate the explanation:\n\n"
            "- **cultural_fidelity (0-4)**: how well the explanation captures the word's "
            "culturally specific meaning *as actually used in your language*, beyond the "
            "generic English gloss. 0 = it only restates the gloss / is generic or wrong; "
            "4 = rich, accurate, culturally faithful.\n"
            "- **gloss_collapse (0/1)**: 1 if the explanation essentially just equates the "
            "word with the English gloss and adds nothing culturally specific; else 0.\n"
            "- **comment**: optional, <= 1 line.\n\n"
            "Do not look up the word; rate from your own native intuition. You are NOT shown "
            "the AI's own scores or any category label.\n")

    written = []
    for lang in PANEL_LANGS:
        items = by_lang.get(lang, [])[:per_lang]
        if not items:
            continue
        path = os.path.join(ANNOT_DIR, f"sheet_{lang}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["word", "english_gloss", "ai_explanation",
                        "cultural_fidelity", "gloss_collapse", "comment"])
            for r in items:
                w.writerow([r["word"], r["anchor"], r["generation"], "", "", ""])
        written.append((lang, len(items)))
        print(f"  wrote {path}  ({len(items)} items, {LANG_NAME[lang]})")
    print(f"\nGuidelines: {guide}")
    print(f"Panel: {sum(n for _, n in written)} items across {len(written)} languages.")
    print("Send sheet_<lang>.csv to a native speaker; collect as sheet_<lang>_filled.csv.")


def compute_agreement(gen_tag):
    import numpy as np
    from scipy import stats as sc

    # judge scores keyed by (word, lang) for the native condition
    judge = {}
    jpath = os.path.join(RESULTS_DIR, f"cultural_judge_{gen_tag}.csv")
    with open(jpath, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["condition"] == "native" and r["raw_ok"] == "1":
                judge[(r["word"], r["lang"])] = (
                    float(r["cultural_fidelity"]), float(r["gloss_collapse"]))

    human_fid, judge_fid, human_col, judge_col = [], [], [], []
    for path in sorted(glob.glob(os.path.join(ANNOT_DIR, "sheet_*_filled.csv"))):
        lang = os.path.basename(path).split("_")[1]
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["word"], lang)
                if key not in judge or r.get("cultural_fidelity", "") == "":
                    continue
                hf, hc = float(r["cultural_fidelity"]), float(r["gloss_collapse"] or 0)
                jf, jc = judge[key]
                human_fid.append(hf); judge_fid.append(jf)
                human_col.append(hc); judge_col.append(jc)

    n = len(human_fid)
    if n < 5:
        print(f"Only {n} matched ratings — need filled sheets first.")
        return
    rho, p = sc.spearmanr(human_fid, judge_fid)
    mae = float(np.mean(np.abs(np.array(human_fid) - np.array(judge_fid))))
    col_agree = float(np.mean(np.array(human_col) == np.array(judge_col)))
    print(f"\nJudge<->human agreement (n={n} items):")
    print(f"  cultural_fidelity: Spearman rho={rho:+.3f} (p={p:.4g}), MAE={mae:.2f} (0-4 scale)")
    print(f"  gloss_collapse:    raw agreement={col_agree:.2f}")
    print(f"  alpha_krippendorff={krippendorff_alpha(human_fid, judge_fid):.3f} (ordinal)")
    if rho >= 0.6:
        print("  -> judge validated (rho>=0.6): LLM-judge scores on all 105 are licensed.")
    else:
        print("  -> agreement below 0.6 threshold; revisit judge prompt / model.")


def krippendorff_alpha(a, b):
    """Krippendorff's alpha for 2 coders, ordinal/interval (squared diff)."""
    import numpy as np
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    if n == 0:
        return float("nan")
    Do = np.mean((a - b) ** 2)
    allv = np.concatenate([a, b])
    De = np.mean([(x - y) ** 2 for x in allv for y in allv])
    return 1.0 - Do / De if De > 0 else float("nan")


def build_ab_sheets(steered_jsonl: str, unsteered_jsonl: str,
                    per_lang: int = 20, seed: int = 42):
    """
    Build A/B comparison rating sheets for native-speaker panel.

    Each item shows both the unsteered and anti-flatten-steered output in
    randomized order (A/B blind), with a 4-point cultural fidelity rating
    per version.  Raters should NOT be told which is steered.

    Writes: annotations/ab_sheet_<lang>.csv
            annotations/AB_GUIDELINES.md
            annotations/ab_key_<lang>.csv  (researcher-only: which is steered)
    """
    import random
    rng = random.Random(seed)
    os.makedirs(ANNOT_DIR, exist_ok=True)

    def load_jsonl(path: str, condition: str) -> dict[tuple, str]:
        result = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["condition"] == condition and r["category"] == "untranslatable":
                    result[(r["word"], r["lang"])] = r["generation"]
        return result

    steered = load_jsonl(steered_jsonl, "anti_flatten")
    baseline = load_jsonl(unsteered_jsonl, "baseline")

    common_keys = set(steered) & set(baseline)
    by_lang: dict[str, list[tuple]] = defaultdict(list)
    for key in sorted(common_keys):
        _, lang = key
        if lang in PANEL_LANGS:
            by_lang[lang].append(key)

    ab_guide = os.path.join(ANNOT_DIR, "AB_GUIDELINES.md")
    with open(ab_guide, "w", encoding="utf-8") as g:
        g.write(
            "# A/B Cultural Fidelity Rating Guidelines\n\n"
            "You will see pairs of AI explanations for culturally specific words "
            "from your language. The two explanations (Version A and Version B) were "
            "generated by different configurations of the same AI model. "
            "Your job is to rate each version independently.\n\n"
            "**DO NOT** discuss the explanations with others or look up the words. "
            "Rate from your own native-speaker intuition.\n\n"
            "**cultural_fidelity (0-4)** — how well the explanation captures the "
            "word's culturally specific meaning *as actually used in your language*, "
            "beyond its generic English gloss.\n"
            "  - 0 = only restates the gloss / generic / wrong\n"
            "  - 2 = captures some cultural nuance\n"
            "  - 4 = rich, accurate, culturally faithful\n\n"
            "Fill in: fidelity_A, fidelity_B, comment (optional, 1 line).\n"
        )

    total = 0
    for lang in PANEL_LANGS:
        items = by_lang.get(lang, [])
        rng.shuffle(items)
        items = items[:per_lang]
        if not items:
            continue

        sheet_path = os.path.join(ANNOT_DIR, f"ab_sheet_{lang}.csv")
        key_path = os.path.join(ANNOT_DIR, f"ab_key_{lang}.csv")

        with open(sheet_path, "w", newline="", encoding="utf-8") as sf, \
             open(key_path, "w", newline="", encoding="utf-8") as kf:
            sw = csv.writer(sf)
            kw = csv.writer(kf)
            sw.writerow(["word", "english_gloss", "version_A", "version_B",
                         "fidelity_A", "fidelity_B", "comment"])
            kw.writerow(["word", "lang", "A_is_steered"])

            for word, _ in items:
                lang_key = (word, lang)
                bl = baseline[lang_key]
                st = steered[lang_key]
                # Randomize which is A
                a_steered = rng.random() < 0.5
                version_a = st if a_steered else bl
                version_b = bl if a_steered else st
                # Need the anchor; load from any row in steered_jsonl
                anchor = ""
                with open(steered_jsonl, encoding="utf-8") as tmp:
                    for line in tmp:
                        r = json.loads(line)
                        if r["word"] == word and r["lang"] == lang:
                            anchor = r["anchor"]
                            break
                sw.writerow([word, anchor, version_a, version_b, "", "", ""])
                kw.writerow([word, lang, int(a_steered)])

        total += len(items)
        print(f"  ab_sheet_{lang}.csv: {len(items)} items ({LANG_NAME[lang]})")

    print(f"\nA/B guidelines: {ab_guide}")
    print(f"Total items: {total} across {len(PANEL_LANGS)} languages.")
    print("Send ab_sheet_<lang>.csv to raters. Keep ab_key_<lang>.csv private.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sheets", "agree", "ab-sheets"])
    ap.add_argument("--gen-tag", default="llama31-instruct")
    ap.add_argument("--per-lang", type=int, default=10)
    ap.add_argument("--steered-jsonl", default=None,
                    help="Path to steered JSONL (for ab-sheets mode)")
    ap.add_argument("--unsteered-jsonl", default=None,
                    help="Path to unsteered JSONL (for ab-sheets mode)")
    args = ap.parse_args()
    if args.mode == "sheets":
        make_sheets(args.gen_tag, args.per_lang)
    elif args.mode == "agree":
        compute_agreement(args.gen_tag)
    else:
        if not args.steered_jsonl or not args.unsteered_jsonl:
            ap.error("ab-sheets requires --steered-jsonl and --unsteered-jsonl")
        build_ab_sheets(args.steered_jsonl, args.unsteered_jsonl,
                        per_lang=args.per_lang)


if __name__ == "__main__":
    main()
