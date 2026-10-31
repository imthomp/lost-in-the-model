"""
Linguistically-motivated steering control directions (review-5b, #4a).

The current steering experiment uses three control directions: random (norm-matched),
pro_flatten (opposite of the target axis), and the L26 category-probe direction
(orthogonalized against the anchor axis). The reviewer argues these only rule out
*chance* effects, not competing *linguistic* mechanisms.

We add two controls that encode genuine linguistic structure orthogonal to the
untranslatability / anchor-distance hypothesis:

  (A) FREQUENCY AXIS: mean L26 state of words with LOW-Zipf anchors minus
      mean of HIGH-Zipf anchors.  Frequency strongly predicts representational
      geometry (frequent words are better anchored in any distributional model),
      so this tests whether *any* frequency-correlated direction gates output
      language, vs. the anchor-distance axis specifically.

  (B) TRAINING-VOLUME AXIS: mean L26 state of words from LOW-resource languages
      (CC-100 < 5 GB) minus mean from HIGH-resource languages (> 20 GB).
      If training data imbalance drives flattening, this direction should also
      gate output language; if only the anchor axis does, it won't.

Both directions are computed at L26 (the same layer as the anchor direction),
normalized to the same residual norm alpha as anti_flatten, and tested at
alpha = 0.04 (the anti_flatten peak).

We generate at the single peak alpha rather than a sweep to keep the job short;
language-detection is by langdetect, within-word comparison (immune to
non-differential detector error).

Usage (GPU):
  python src/steering_controls.py
Output: results/steering_controls.json
"""

import csv
import json
import os
import sys

import numpy as np

DATA_DIR    = "data"
RESULTS_DIR = "results"

GEN_MODEL     = "meta-llama/Llama-3.1-8B-Instruct"
PROBE_LAYER   = 25            # 0-indexed = L26
OUTPUT_LAYERS = list(range(20, 31))
ALPHA         = 0.04
LIMIT         = 60            # match the main steering experiment

# CC-100 training sizes (GB) — from training_data_corr.py; omit English
TRAIN_GB = {
    "de": 66.6, "fr": 55.7, "ru": 50.0, "es": 45.7,
    "it": 26.8, "pt": 23.2, "nl": 18.4, "ja": 26.1, "ar": 17.7,
    "cs": 11.3, "tr": 8.2,  "ko": 7.8,  "el": 8.5,
    "da": 5.2,  "no": 4.4,  "fi": 4.3,  "hi": 5.8,
    "ca": 2.0,  "ur": 0.9,  "sw": 0.5,  "cy": 0.3,
    "iu": 0.01, "qu": 0.01,  "yo": 0.01,
}

HIGH_GB = 20.0   # > 20 GB = high-resource
LOW_GB  = 5.0    # < 5 GB  = low-resource

LANG_NAME = {
    "ar": "Arabic", "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish",
    "de": "German", "el": "Greek", "es": "Spanish", "fi": "Finnish", "fr": "French",
    "hi": "Hindi", "id": "Indonesian", "it": "Italian", "iu": "Inuktitut",
    "ja": "Japanese", "ko": "Korean", "nl": "Dutch", "no": "Norwegian",
    "pt": "Portuguese", "qu": "Quechua", "ru": "Russian", "th": "Thai",
    "tr": "Turkish", "ur": "Urdu", "yo": "Yoruba",
}


def load_words_and_sents():
    from collections import defaultdict
    words, ctrl = [], []
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["lang"] not in LANG_NAME:
                continue
            if r["category"] == "untranslatable":
                words.append(r)
            elif r["category"] == "control":
                ctrl.append(r)
    sents = defaultdict(list)
    with open(os.path.join(DATA_DIR, "sentences.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sents[(r["word"], r["lang"])].append(r["sentence"])
    anc = {}
    with open(os.path.join(DATA_DIR, "anchor_sentences.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            anc[r["anchor"]] = r["sentence"]
    return words, ctrl, dict(sents), anc


def zipf_freq(anchor):
    from wordfreq import zipf_frequency
    tok = anchor.split()[0] if anchor.split() else anchor
    try:
        return float(zipf_frequency(tok.strip(".,;:"), "en"))
    except Exception:
        return 0.0


def word_state(model, tok, sentence, word, device, layers):
    import torch
    enc = tok(sentence, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    toks = tok.convert_ids_to_tokens(enc["input_ids"][0])
    first = word.split()[0].lower()
    idx = [i for i, t in enumerate(toks)
           if first in t.lower().replace("##","").replace("▁","").replace("Ġ","")]
    idx = idx or list(range(1, len(toks) - 1))
    return {l: out.hidden_states[l + 1][0, idx, :].mean(0).float().cpu().numpy()
            for l in layers}


def compute_all_directions(model, tok, words, controls, sents, anc, device):
    """Returns: dirs (anti_flatten per layer), freq_dir, volume_dir (all at L26+)."""
    diffs_per_layer = {l: [] for l in OUTPUT_LAYERS}
    high_freq_states, low_freq_states = [], []
    high_vol_states, low_vol_states = [], []
    untr_l26, ctrl_l26 = [], []

    # compute Zipf frequencies
    zfreqs = [zipf_freq(w["anchor"]) for w in words]
    med_zipf = float(np.median([z for z in zfreqs if z > 0]))

    print(f"  Zipf median = {med_zipf:.2f}; computing word states ...")

    for w, zf in zip(words, zfreqs):
        ws = sents.get((w["word"], w["lang"]), [])
        as_ = anc.get(w["anchor"])
        if not ws or not as_:
            continue
        wst = word_state(model, tok, ws[0], w["word"], device, OUTPUT_LAYERS)
        ast = word_state(model, tok, as_, w["anchor"], device, OUTPUT_LAYERS)
        for l in OUTPUT_LAYERS:
            diffs_per_layer[l].append(wst[l] - ast[l])
        # frequency grouping (split on median)
        if zf > 0:
            if zf >= med_zipf:
                high_freq_states.append(wst[PROBE_LAYER])
            else:
                low_freq_states.append(wst[PROBE_LAYER])
        # volume grouping
        gb = TRAIN_GB.get(w["lang"], 0.0)
        if gb >= HIGH_GB:
            high_vol_states.append(wst[PROBE_LAYER])
        elif gb <= LOW_GB:
            low_vol_states.append(wst[PROBE_LAYER])
        untr_l26.append(wst[PROBE_LAYER])

    for w in controls:
        ws = sents.get((w["word"], w["lang"]), [])
        if not ws:
            continue
        st = word_state(model, tok, ws[0], w["word"], device, [PROBE_LAYER])
        ctrl_l26.append(st[PROBE_LAYER])

    # anchor (anti_flatten) direction
    dirs = {}
    for l in OUTPUT_LAYERS:
        v = np.mean(diffs_per_layer[l], axis=0)
        dirs[l] = v / (np.linalg.norm(v) + 1e-8)

    def _axis(low_states, high_states, label):
        if not low_states or not high_states:
            print(f"  WARNING: {label} axis has 0 words in one group; returning zeros")
            return np.zeros(dirs[PROBE_LAYER].shape)
        v = np.mean(low_states, axis=0) - np.mean(high_states, axis=0)
        v = v / (np.linalg.norm(v) + 1e-8)
        cos = float(abs(np.dot(v, dirs[PROBE_LAYER])))
        print(f"  |cos({label}, anchor)| = {cos:.3f}")
        return v

    freq_dir   = _axis(low_freq_states, high_freq_states, "freq")
    volume_dir = _axis(low_vol_states, high_vol_states, "volume")

    print(f"  n high-freq={len(high_freq_states)} low-freq={len(low_freq_states)}")
    print(f"  n high-vol={len(high_vol_states)} low-vol={len(low_vol_states)}")

    # probe direction (orthogonalized against anchor at L26)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = np.array(untr_l26 + ctrl_l26)
    y = np.array([1]*len(untr_l26) + [0]*len(ctrl_l26))
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X), y)
    probe_raw = clf.coef_[0] / (sc.scale_ + 1e-8)
    probe_raw = probe_raw / (np.linalg.norm(probe_raw) + 1e-8)
    a = dirs[PROBE_LAYER]
    cos_probe_anchor_raw = float(abs(np.dot(probe_raw, a)))
    angle_probe_anchor_deg = float(np.degrees(np.arccos(np.clip(cos_probe_anchor_raw, 0, 1))))
    print(f"  |cos(probe_raw, anchor)| = {cos_probe_anchor_raw:.4f}  angle = {angle_probe_anchor_deg:.1f}°")
    probe = probe_raw - (probe_raw @ a) * a
    probe = probe / (np.linalg.norm(probe) + 1e-8)
    print(f"  |cos(probe, anchor)| after orth = {abs(float(probe @ a)):.3f}")

    return dirs, freq_dir, volume_dir, probe, angle_probe_anchor_deg


def steer_and_generate(model, tok, words, sents, dirs, freq_dir, volume_dir, probe, device):
    import torch
    from langdetect import detect

    def make_hooks(mode):
        handles = []
        rng = np.random.default_rng(0)
        for l in OUTPUT_LAYERS:
            if mode == "baseline":
                continue
            elif mode == "anti_flatten":
                v = dirs[l]
            elif mode == "freq":
                v = freq_dir
            elif mode == "volume":
                v = volume_dir
            elif mode == "probe":
                v = probe
            elif mode == "random":
                r = rng.standard_normal(dirs[l].shape).astype(np.float32)
                v = r / (np.linalg.norm(r) + 1e-8)
            else:
                v = np.zeros(dirs[l].shape, dtype=np.float32)
            vt = torch.tensor(v.astype(np.float32), dtype=model.dtype, device=device)

            def hook(mod, inp, out, vt=vt):
                h = out[0] if isinstance(out, tuple) else out
                scale = ALPHA * h.norm(dim=-1, keepdim=True) / (vt.norm() + 1e-8)
                h = h + scale * vt
                return (h,) + out[1:] if isinstance(out, tuple) else h
            handles.append(model.model.layers[l].register_forward_hook(hook))
        return handles

    conditions = ["baseline", "anti_flatten", "freq", "volume", "probe", "random"]
    results = {c: [] for c in conditions}

    for w in words:
        ws = sents.get((w["word"], w["lang"]), [])
        if not ws:
            continue
        prompt = (f"Briefly explain what the {LANG_NAME.get(w['lang'], w['lang'])} "
                  f"word \"{w['word']}\" means and what makes it distinctive.")
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=128).to(device)
        for cond in conditions:
            handles = make_hooks(cond)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=80, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            for h in handles:
                h.remove()
            new_toks = out[0, enc["input_ids"].shape[1]:]
            text = tok.decode(new_toks, skip_special_tokens=True)
            try:
                lang = detect(text)
            except Exception:
                lang = "en"
            is_native = (lang == w["lang"])
            results[cond].append({
                "word": w["word"], "lang": w["lang"],
                "native_lang": w["lang"], "detected": lang, "is_native": is_native,
                "text": text[:120],
            })
        print(f"  {w['lang']}:{w['word']} done")

    return results


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    device = "cuda"
    print(f"Loading {GEN_MODEL} ...")
    tok = AutoTokenizer.from_pretrained(GEN_MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        GEN_MODEL, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map={"": 0}).eval()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    words, ctrl, sents, anc = load_words_and_sents()
    # sort by baseline flattening (most flattened first), take LIMIT
    den_path = os.path.join(RESULTS_DIR, "d_en_meta-llama_Llama-3.1-8B.csv")
    den = {}
    if os.path.exists(den_path):
        with open(den_path) as f:
            for r in csv.DictReader(f):
                if int(r["layer"]) == PROBE_LAYER + 1:
                    den[(r["word"], r["lang"])] = float(r["d_en"])
    words.sort(key=lambda r: den.get((r["word"], r["lang"]), 1.0))
    words = words[:LIMIT]
    print(f"{len(words)} untranslatables, {len(ctrl)} controls")

    print("Computing directions ...")
    dirs, freq_dir, volume_dir, probe, angle_probe_anchor = compute_all_directions(
        model, tok, words, ctrl, sents, anc, device)

    if "--angle-only" in sys.argv:
        path = os.path.join(RESULTS_DIR, "steering_probe_angle.json")
        json.dump({"model": GEN_MODEL, "layer": PROBE_LAYER + 1, "n_words": len(words),
                   "n_ctrl": len(ctrl), "angle_probe_anchor_deg": angle_probe_anchor,
                   "cos_probe_anchor": float(np.cos(np.radians(angle_probe_anchor)))},
                  open(path, "w"), indent=2)
        print(f"Saved {path}")
        return

    print(f"\nGenerating under {len(words)} words × 6 conditions (alpha={ALPHA}) ...")
    results = steer_and_generate(model, tok, words, sents, dirs,
                                 freq_dir, volume_dir, probe, device)

    # summarize
    summary = {}
    for cond, rows in results.items():
        native_rate = float(np.mean([r["is_native"] for r in rows])) if rows else 0.0
        by_lang = {}
        for r in rows:
            by_lang.setdefault(r["lang"], []).append(r["is_native"])
        n_switched = sum(1 for v in by_lang.values() if any(v))
        summary[cond] = {
            "native_rate": native_rate,
            "n_langs": len(by_lang),
            "n_langs_switched": n_switched,
        }
        print(f"  {cond:15s}  native_rate={native_rate:.3f}  "
              f"langs_switched={n_switched}/{len(by_lang)}")

    out = {"alpha": ALPHA, "n_words": len(words),
           "angle_probe_anchor_deg": angle_probe_anchor,
           "summary": summary,
           "per_word": {k: v for k, v in results.items()}}
    path = os.path.join(RESULTS_DIR, "steering_controls.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
