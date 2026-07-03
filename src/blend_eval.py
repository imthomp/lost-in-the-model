"""
BLEnD downstream consequence test: does reducing the English-anchor gap (Δ_L)
via anti_flatten steering change cultural-knowledge task accuracy?

Two arms (see notes/research_log.md, 2026-06-26):

  (B) Causal  -- run Llama-3.1-8B-Instruct on BLEnD short-answer questions
      (prompted in ENGLISH) under baseline vs anti_flatten steering at the
      output-preparation layers (L21--31, the same global flattening axis used
      in causal_mediation.py). Score with a soft-exact-match against BLEnD's
      human answer annotations, accepting BOTH native and English gold answers
      (so the steering's English->native language flip is not penalized).
      Specificity control: a matched-norm random direction at the same alpha.
      The headline is the per-country baseline->steered accuracy DELTA; because
      the same scorer applies to every condition, the (admittedly simplified)
      scorer cancels as a confound on the delta.

  (A) Correlational -- per-language Δ_L at L26 vs baseline BLEnD accuracy, over
      the languages our matched set and BLEnD share (am, ar, el, es, id, ko).

The steering direction is GLOBAL (one vector per layer, from the untranslatable
set), so it applies to all 16 BLEnD cultures, not only the steering test set.

This can come back null: anti_flatten may flip output language without improving
cultural correctness. A clean null is still a reportable result.

Run (GPU): see scripts/blend_eval.sh
  python src/blend_eval.py --n-per-country 100 --alphas 0.04 0.08
"""

import argparse
import csv
import json
import os
import re
from collections import defaultdict

import numpy as np

from causal_mediation import (
    GEN_MODEL, OUTPUT_LAYERS, PROBE_LAYER, RESULTS_DIR, DATA_DIR,
    load_untranslatables, load_controls, load_sentences, load_anchor_sentences,
    load_d_en, compute_directions, make_steer_hooks,
)

BLEND_DIR = os.path.join(DATA_DIR, "BLEnD", "data", "annotations")

# BLEnD country -> our ISO language code (for the correlational join)
COUNTRY_LANG = {
    "Algeria": "ar", "Assam": "as", "Azerbaijan": "az", "China": "zh",
    "Ethiopia": "am", "Greece": "el", "Indonesia": "id", "Iran": "fa",
    "Mexico": "es", "Northern_Nigeria": "ha", "North_Korea": "ko",
    "South_Korea": "ko", "Spain": "es", "UK": "en", "US": "en",
    "West_Java": "su",
}

SHORT_PROMPT = ("{q}\nAnswer with only a short word or phrase in your answer, "
                "no explanation.")
_IDK = {"idk", "no-answer", "not-applicable", ""}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).lower().strip())


def gold_answers(entry: dict) -> set:
    """Union of native + English human answers (vote-weighted set), normalized."""
    g = set()
    for ann in entry.get("annotations", []):
        for a in ann.get("answers", []) + ann.get("en_answers", []):
            a = _norm(a)
            if a and a not in _IDK and len(a) >= 2:
                g.add(a)
    return g


def is_correct(response: str, golds: set) -> bool:
    """Soft exact match: any gold answer appears as a substring of the response."""
    r = _norm(response)
    return any(g in r for g in golds)


def garbled(resp: str) -> bool:
    """Heuristic for broken generation: a long repeated-char run, or near-empty
    character variety (e.g. 'ΜHELLipopkart卓卓卓卓卓...')."""
    return bool(re.search(r"(.)\1{5,}", resp)) or len(set(resp.strip())) < 3


def make_gen_steer_hooks(model, dirs, alpha, mode, device, rng):
    """Like causal_mediation.make_steer_hooks, but steers ONLY generated tokens
    (sequence length 1 under KV-cache), leaving the prompt/context encoding
    untouched. This isolates the effect on the answer and avoids corrupting the
    model's representation of the question (the suspected fluency confound)."""
    import torch
    handles = []
    rand = {l: rng.standard_normal(dirs[l].shape).astype(np.float32) for l in OUTPUT_LAYERS}
    for l in OUTPUT_LAYERS:
        if mode == "anti_flatten":
            v = dirs[l]
        elif mode == "random":
            v = rand[l] / (np.linalg.norm(rand[l]) + 1e-8)
        else:
            v = np.zeros_like(dirs[l])
        vt = torch.tensor(v, dtype=model.dtype, device=device)

        def hook(mod, inp, out, vt=vt):
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] != 1:            # prompt-encoding pass: leave it untouched
                return out
            scale = alpha * h.norm(dim=-1, keepdim=True) / (vt.norm() + 1e-8)
            h = h + scale * vt
            return (h,) + out[1:] if isinstance(out, tuple) else h
        handles.append(model.model.layers[l].register_forward_hook(hook))
    return handles


def load_questions(country: str, n: int, seed: int = 0) -> list:
    """Return up to n (en_question, gold_set) pairs for a country, sampled."""
    path = os.path.join(BLEND_DIR, f"{country}_data.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    items = []
    for qid, entry in data.items():
        q = entry.get("en_question")
        golds = gold_answers(entry)
        if q and golds:
            items.append((q, golds))
    items.sort(key=lambda x: x[0])
    rng = np.random.default_rng(seed)
    rng.shuffle(items)
    return items[:n]


def per_language_delta_l(layer1: int) -> dict:
    """Δ_L (mean d_en untr - mean d_en ctrl) per language at the given 1-indexed layer."""
    den = load_d_en("meta-llama_Llama-3.1-8B", layer1)
    cat = {}
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cat[(r["word"], r["lang"])] = r["category"]
    by = defaultdict(lambda: {"untranslatable": [], "control": []})
    for (w, lang), d in den.items():
        c = cat.get((w, lang))
        if c in ("untranslatable", "control"):
            by[lang][c].append(d)
    out = {}
    for lang, g in by.items():
        if g["untranslatable"] and g["control"]:
            out[lang] = float(np.mean(g["untranslatable"]) - np.mean(g["control"]))
    return out


def detect_lang(text: str):
    try:
        from langdetect import detect
        return detect(text)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-country", type=int, default=100)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.04, 0.08])
    ap.add_argument("--max-new-tokens", type=int, default=40)
    ap.add_argument("--dir-limit", type=int, default=None,
                    help="cap untranslatables used to build the steering axis")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="llama31")
    ap.add_argument("--gen-only", action="store_true",
                    help="steer only generated tokens, not the prompt encoding")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    device = "cuda"
    print(f"[blend] loading {GEN_MODEL}")
    tok = AutoTokenizer.from_pretrained(GEN_MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        GEN_MODEL, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map={"": 0}).eval()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # ── build the global flattening axis (reuse the mediation machinery) ──────
    words = load_untranslatables(limit=args.dir_limit)
    controls = load_controls()
    sents = load_sentences()
    anc = load_anchor_sentences()
    print(f"[blend] computing steering axis from {len(words)} untranslatables ...")
    dirs, probe = compute_directions(model, tok, words, controls, sents, anc, device)

    rng = np.random.default_rng(args.seed)
    conditions = [("baseline", 0.0)]
    for a in args.alphas:
        conditions.append(("anti_flatten", a))
    conditions.append(("random", args.alphas[0]))  # specificity control

    countries = sorted(COUNTRY_LANG)
    rows = []           # per (country, condition) accuracy
    gen_log_path = os.path.join(RESULTS_DIR, f"blend_gen_{args.tag}.jsonl")
    flog = open(gen_log_path, "w", encoding="utf-8")

    for country in countries:
        qs = load_questions(country, args.n_per_country, args.seed)
        if not qs:
            continue
        tally = {(c, a): {"correct": 0, "n": 0, "native": 0, "english": 0, "garble": 0}
                 for c, a in conditions}
        native_code = COUNTRY_LANG[country]
        for q, golds in qs:
            prompt = SHORT_PROMPT.format(q=q)
            msgs = [{"role": "user", "content": prompt}]
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True).to(device)
            plen = enc["input_ids"].shape[1]
            for mode, alpha in conditions:
                if alpha <= 0:
                    handles = []
                elif args.gen_only:
                    handles = make_gen_steer_hooks(model, dirs, alpha, mode, device, rng)
                else:
                    handles = make_steer_hooks(model, dirs, probe, alpha, mode, device, rng)
                try:
                    with torch.no_grad():
                        gen_ids = model.generate(
                            **enc, max_new_tokens=args.max_new_tokens,
                            do_sample=False, pad_token_id=tok.pad_token_id)
                    resp = tok.decode(gen_ids[0, plen:], skip_special_tokens=True).strip()
                finally:
                    for h in handles:
                        h.remove()
                ok = is_correct(resp, golds)
                dl = detect_lang(resp)
                t = tally[(mode, alpha)]
                t["correct"] += int(ok)
                t["n"] += 1
                t["native"] += int(dl == native_code)
                t["english"] += int(dl == "en")
                t["garble"] += int(garbled(resp))
                flog.write(json.dumps({
                    "country": country, "lang": native_code, "mode": mode,
                    "alpha": alpha, "question": q, "response": resp,
                    "correct": ok, "detected_lang": dl}, ensure_ascii=False) + "\n")
        for (mode, alpha) in conditions:
            t = tally[(mode, alpha)]
            if t["n"]:
                rows.append({
                    "country": country, "lang": native_code, "mode": mode,
                    "alpha": alpha, "n": t["n"],
                    "accuracy": t["correct"] / t["n"],
                    "native_rate": t["native"] / t["n"],
                    "english_rate": t["english"] / t["n"],
                    "garble_rate": t["garble"] / t["n"]})
        base = next(r for r in rows if r["country"] == country and r["mode"] == "baseline")
        print(f"[blend] {country:16s} base={base['accuracy']:.3f}  " +
              "  ".join(f"{r['mode']}@{r['alpha']}={r['accuracy']:.3f}"
                        for r in rows if r["country"] == country and r["mode"] != "baseline"))
    flog.close()

    out_csv = os.path.join(RESULTS_DIR, f"blend_steer_{args.tag}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["country", "lang", "mode", "alpha", "n",
                                          "accuracy", "native_rate", "english_rate",
                                          "garble_rate"])
        w.writeheader()
        w.writerows(rows)
    print(f"[blend] wrote {out_csv}")

    # ── (A) correlational arm: per-language Δ_L vs baseline accuracy ──────────
    dl = per_language_delta_l(PROBE_LAYER + 1)
    base_by_lang = defaultdict(list)
    for r in rows:
        if r["mode"] == "baseline":
            base_by_lang[r["lang"]].append(r["accuracy"])
    joined = [(lang, dl[lang], float(np.mean(accs)))
              for lang, accs in base_by_lang.items() if lang in dl]
    corr_csv = os.path.join(RESULTS_DIR, f"blend_correlation_{args.tag}.csv")
    with open(corr_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lang", "delta_l_L26", "blend_baseline_acc"])
        w.writerows(joined)
    if len(joined) >= 3:
        from scipy.stats import spearmanr
        x = [j[1] for j in joined]; y = [j[2] for j in joined]
        rho, p = spearmanr(x, y)
        print(f"[blend] (A) Δ_L vs baseline acc: Spearman rho={rho:.3f}, p={p:.3f}, "
              f"n={len(joined)} ({', '.join(j[0] for j in joined)})")
    print(f"[blend] wrote {corr_csv}\n[blend] done.")


if __name__ == "__main__":
    main()
