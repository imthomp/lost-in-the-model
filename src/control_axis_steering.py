"""
Axis-specificity test for the steering result (GLM-5.3 round-3, P1).

The anti-flatten steering direction is mean(e_word − e_anchor) over untranslatable
words. Reviewers ask: is the effect specific to untranslatables, or would a
generically-constructed English-vs-native axis (derivable from control words) do
the same thing?

This script builds a *control-word axis* = mean(e_ctrl − e_exact_translation)
over control words at L21-31, and compares three steering conditions:
  (A) untr_axis_on_untr   — original anti_flatten (reference)
  (B) ctrl_axis_on_untr   — KEY TEST: control-word axis applied to untranslatable prompts
  (C) untr_axis_on_ctrl   — anti_flatten axis applied to control-word prompts

If (B) produces similar native-response rate to (A), the effect is generic
language routing. If (B) is substantially weaker, the untranslatable-specific
component is genuinely distinct.

Also reports |cos(ctrl_axis, untr_axis)| to quantify how parallel the two directions
are.

Usage (GPU, A100 ~45 min):
    python src/control_axis_steering.py [--alpha FLOAT] [--limit N]

Output:
    results/control_axis_steering.json
"""

import argparse
import csv
import json
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")

GEN_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
OUTPUT_LAYERS = list(range(20, 31))   # L21-31 (0-indexed: 20-30)
ALPHA_DEFAULT = 0.04
MAX_NEW_TOKENS = 80

LANG_NAME = {
    "ar": "Arabic", "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish",
    "de": "German", "el": "Greek", "es": "Spanish", "fi": "Finnish", "fr": "French",
    "hi": "Hindi", "id": "Indonesian", "is": "Icelandic", "it": "Italian",
    "iu": "Inuktitut", "ja": "Japanese", "ko": "Korean", "nl": "Dutch",
    "no": "Norwegian", "pt": "Portuguese", "qu": "Quechua", "ru": "Russian",
    "sw": "Swahili", "tl": "Tagalog", "th": "Thai", "tr": "Turkish",
    "ur": "Urdu", "yo": "Yoruba",
}


def load_data(limit_untr=None, limit_ctrl=None):
    words, controls = [], []
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["category"] == "untranslatable":
                words.append(r)
            elif r["category"] == "control":
                controls.append(r)
    if limit_untr:
        words = words[:limit_untr]
    if limit_ctrl:
        controls = controls[:limit_ctrl]

    from collections import defaultdict
    sents = defaultdict(list)
    with open(os.path.join(DATA_DIR, "sentences.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sents[(r["word"], r["lang"])].append(r["sentence"])

    anc_sents = {}
    with open(os.path.join(DATA_DIR, "anchor_sentences.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            anc_sents[r["anchor"]] = r["sentence"]

    return words, controls, dict(sents), anc_sents


def word_state(model, tok, sentence, word_surface, device, layers):
    """Return {layer_idx: mean-pooled hidden state} for target word tokens."""
    import torch
    enc = tok(sentence, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    toks = tok.convert_ids_to_tokens(enc["input_ids"][0])
    first = word_surface.split()[0].lower()
    idx = [i for i, t in enumerate(toks)
           if first in t.lower().replace("##", "").replace("▁", "").replace("Ġ", "")]
    idx = idx or list(range(1, len(toks) - 1))
    return {l: out.hidden_states[l + 1][0, idx, :].mean(0).float().cpu().numpy()
            for l in layers}


def build_axis(model, tok, items, sents, anc_sents, device):
    """Build the mean(word_state − anchor_state) direction per layer.
    `items` is a list of word dicts; uses items[*]['anchor'] for the anchor."""
    diffs = {l: [] for l in OUTPUT_LAYERS}
    skipped = 0
    for item in items:
        ws_list = sents.get((item["word"], item["lang"]), [])
        anc_sent = anc_sents.get(item["anchor"])
        if not ws_list or not anc_sent:
            skipped += 1
            continue
        w_st = word_state(model, tok, ws_list[0], item["word"], device, OUTPUT_LAYERS)
        a_st = word_state(model, tok, anc_sent, item["anchor"], device, OUTPUT_LAYERS)
        for l in OUTPUT_LAYERS:
            diffs[l].append(w_st[l] - a_st[l])
    print(f"  Built axis from {len(items) - skipped}/{len(items)} items")
    axis = {}
    for l in OUTPUT_LAYERS:
        if not diffs[l]:
            axis[l] = np.zeros(diffs[OUTPUT_LAYERS[0]][0].shape, dtype=np.float32)
        else:
            v = np.mean(diffs[l], axis=0)
            axis[l] = (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)
    return axis


def make_hooks(model, axis, alpha, device):
    import torch
    handles = []
    for l in OUTPUT_LAYERS:
        vt = torch.tensor(axis[l], dtype=model.dtype, device=device)

        def hook(mod, inp, out, vt=vt, alpha=alpha):
            h = out[0] if isinstance(out, tuple) else out
            scale = alpha * h.norm(dim=-1, keepdim=True) / (vt.norm() + 1e-8)
            h = h + scale * vt
            return (h,) + out[1:] if isinstance(out, tuple) else h
        handles.append(model.model.layers[l].register_forward_hook(hook))
    return handles


def run_condition(model, tok, items, axis, alpha, device, label):
    """Generate with steering and return list of {word, lang, text, is_native}."""
    import torch
    try:
        from langdetect import detect, DetectorFactory
        DetectorFactory.seed = 0
    except ImportError:
        detect = lambda x: "und"

    results = []
    for item in items:
        lang = item["lang"]
        word = item["word"]
        lang_name = LANG_NAME.get(lang, lang)
        prompt = (f"Briefly explain what the {lang_name} word \"{word}\" "
                  f"means and what makes it distinctive.")
        enc = tok(prompt, return_tensors="pt", truncation=True,
                  max_length=128).to(device)
        handles = make_hooks(model, axis, alpha, device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        for h in handles:
            h.remove()
        new_toks = out[0, enc["input_ids"].shape[1]:]
        text = tok.decode(new_toks, skip_special_tokens=True)
        try:
            detected = detect(text)
        except Exception:
            detected = "und"
        is_native = (detected == lang)
        results.append({"word": word, "lang": lang, "detected": detected,
                        "is_native": is_native, "text": text[:200]})

    rate = sum(r["is_native"] for r in results) / len(results) if results else 0.0
    n_switched = sum(r["is_native"] for r in results)
    print(f"  [{label}] native rate = {rate:.3f} ({n_switched}/{len(results)})")
    return results, rate


def axis_cosine(ax1, ax2):
    """Mean |cos| between two per-layer axis dicts."""
    cosines = []
    for l in OUTPUT_LAYERS:
        if l in ax1 and l in ax2:
            v1, v2 = ax1[l], ax2[l]
            cos = float(abs(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)))
            cosines.append(cos)
    return float(np.mean(cosines)) if cosines else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=ALPHA_DEFAULT)
    ap.add_argument("--limit", type=int, default=None,
                    help="Limit number of untranslatable words (for quick tests)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    words, controls, sents, anc_sents = load_data(limit_untr=args.limit)
    print(f"Loaded: {len(words)} untranslatable, {len(controls)} control")

    if args.dry_run:
        print("Dry run — exiting before model load.")
        return

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    device = "cuda"
    print(f"Loading {GEN_MODEL} ...")
    tok = AutoTokenizer.from_pretrained(GEN_MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        GEN_MODEL, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map={"": 0},
    ).eval()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    print("Building untranslatable axis (anti_flatten) ...")
    untr_axis = build_axis(model, tok, words, sents, anc_sents, device)

    print("Building control-word axis ...")
    ctrl_axis = build_axis(model, tok, controls, sents, anc_sents, device)

    mean_cos = axis_cosine(untr_axis, ctrl_axis)
    print(f"Mean |cos(untr_axis, ctrl_axis)| across L21-31 = {mean_cos:.4f}")

    print("\n--- Condition A: untr_axis applied to untranslatable prompts (reference) ---")
    res_A, rate_A = run_condition(model, tok, words, untr_axis, args.alpha,
                                  device, "untr_axis_on_untr")

    print("\n--- Condition B: ctrl_axis applied to untranslatable prompts (KEY TEST) ---")
    res_B, rate_B = run_condition(model, tok, words, ctrl_axis, args.alpha,
                                  device, "ctrl_axis_on_untr")

    print("\n--- Condition C: untr_axis applied to control prompts ---")
    res_C, rate_C = run_condition(model, tok, controls, untr_axis, args.alpha,
                                  device, "untr_axis_on_ctrl")

    # Null baseline (no steering) for reference
    null_axis = {l: np.zeros_like(v) for l, v in untr_axis.items()}
    print("\n--- Baseline: no steering on untranslatable prompts ---")
    res_null, rate_null = run_condition(model, tok, words, null_axis, 0.0,
                                        device, "baseline_untr")

    out = {
        "alpha": args.alpha,
        "n_untr": len(words),
        "n_ctrl": len(controls),
        "mean_cos_axes": mean_cos,
        "conditions": {
            "untr_axis_on_untr": {"native_rate": rate_A, "n": len(res_A)},
            "ctrl_axis_on_untr": {"native_rate": rate_B, "n": len(res_B)},
            "untr_axis_on_ctrl": {"native_rate": rate_C, "n": len(res_C)},
            "baseline_untr":     {"native_rate": rate_null, "n": len(res_null)},
        },
        "per_word": {
            "untr_axis_on_untr": res_A,
            "ctrl_axis_on_untr": res_B,
            "untr_axis_on_ctrl": res_C,
            "baseline_untr":     res_null,
        },
        "interpretation": {
            "ctrl_axis_matches_untr_axis": abs(rate_B - rate_A) < 0.10,
            "ctrl_axis_near_zero": rate_B < 0.10,
            "note": (
                "If ctrl_axis_on_untr ≈ untr_axis_on_untr: effect is generic "
                "language routing. If ctrl_axis_on_untr ≈ 0: untranslatable-specific. "
                "mean_cos_axes shows geometric similarity of the two directions."
            ),
        },
    }

    out_path = os.path.join(RESULTS_DIR, "control_axis_steering.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {out_path}")
    print(f"\nSUMMARY:")
    print(f"  mean |cos(axes)| = {mean_cos:.3f}")
    print(f"  A (untr_axis → untr prompts): {rate_A:.3f}")
    print(f"  B (ctrl_axis → untr prompts): {rate_B:.3f}  ← KEY TEST")
    print(f"  C (untr_axis → ctrl prompts): {rate_C:.3f}")
    print(f"  Baseline:                      {rate_null:.3f}")


if __name__ == "__main__":
    main()
