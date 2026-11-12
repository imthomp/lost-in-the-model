"""
Causal mediation (Tier 2c): is output-preparation flattening the CAUSE of the
behavioral cultural-fidelity effect, or just correlated with it?

We intervene directly on the mediator. At the output-preparation layers
(L21--31) we add a steering vector to the residual stream and ask two things:

  (M) manipulation check  -- does steering move d_en at L26 in the intended
                             direction? (geometric mediator)
  (Y) behavioral outcome  -- does the model's native-language explanation of the
                             word become more / less culturally faithful?
                             (judged separately by cultural_fidelity_judge.py)

Steering directions (all applied at matched residual-norm fraction alpha):
  anti_flatten : +(word - anchor) direction  -> pushes the word AWAY from its
                 English anchor (d_en up), i.e. REDUCES flattening. Predicted to
                 RAISE cultural fidelity.
  pro_flatten  : -(word - anchor) direction  -> toward the anchor (d_en down),
                 predicted to LOWER fidelity.
  random       : random unit direction, matched norm  -> specificity control,
                 predicted to move neither M nor Y.
  probe        : the L26 probe direction (near-orthogonal to the anchor
                 direction, ~84 deg) -> second specificity control: it separates
                 the word types but is NOT the anchor axis, so it should move Y
                 far less than anti_flatten at equal norm.

If anti_flatten moves BOTH M and Y while the matched-norm controls move neither,
the d_en (flattening) axis is the causal pathway, not an incidental correlate.
A dose-response slope of delta-fidelity on delta-d_en across alphas quantifies
the average causal effect mediated through d_en.

The steering direction is computed FROM THE STEERED MODEL's own activations
(Llama-3.1-8B-Instruct), so direction and intervention are self-consistent.

Modes:
  steer-gen : generate explanations under each steering condition, recording the
              measured d_en at L26; writes results/mediation_gen_{tag}.jsonl
              (judge it with cultural_fidelity_judge.py --gen-tag mediation_{tag})
  mediate   : after judging, join measured d_en + fidelity and report the
              dose-response + specificity tests.

Usage (GPU):
  python src/causal_mediation.py steer-gen --limit 40 --alphas 0 0.04 0.08
  # alpha = per-layer fraction of residual norm added at each of L21..L31
Then:
  python src/cultural_fidelity_judge.py --gen-tag mediation_llama31-instruct
  python src/causal_mediation.py mediate
"""

import argparse
import csv
import json
import os

import numpy as np

DATA_DIR    = "data"
RESULTS_DIR = "results"

GEN_MODEL   = "meta-llama/Llama-3.1-8B-Instruct"
GEN_TAG     = "mediation_llama31-instruct"
OUTPUT_LAYERS = list(range(20, 31))   # 0-indexed L21..L31 (residual outputs)
PROBE_LAYER   = 25                     # 0-indexed = L26

LANG_NAME = {
    "ar": "Arabic", "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish",
    "de": "German", "el": "Greek", "es": "Spanish", "fi": "Finnish", "fr": "French",
    "hi": "Hindi", "id": "Indonesian", "is": "Icelandic", "it": "Italian",
    "iu": "Inuktitut", "ja": "Japanese", "ko": "Korean", "nl": "Dutch",
    "no": "Norwegian", "pt": "Portuguese", "qu": "Quechua", "ru": "Russian",
    "sw": "Swahili", "th": "Thai", "tl": "Tagalog", "tr": "Turkish",
    "ur": "Urdu", "yo": "Yoruba",
}
NATIVE_PROMPT_EN = ("Briefly explain what the {lang} word “{w}” means "
                    "and what makes it distinctive.")


# ── data ──────────────────────────────────────────────────────────────────────

def load_untranslatables(limit=None):
    rows = []
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["category"] == "untranslatable" and r["lang"] in LANG_NAME:
                rows.append(r)
    # prefer words with strongest baseline flattening if d_en available
    den = load_d_en("meta-llama_Llama-3.1-8B", PROBE_LAYER + 1)
    rows.sort(key=lambda r: den.get((r["word"], r["lang"]), 1.0))  # most flattened first
    return rows[:limit] if limit else rows


def load_controls():
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        return [r for r in csv.DictReader(f)
                if r["category"] == "control" and r["lang"] in LANG_NAME]


def load_sentences():
    from collections import defaultdict
    out = defaultdict(list)
    with open(os.path.join(DATA_DIR, "sentences.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(r["word"], r["lang"])].append(r["sentence"])
    return dict(out)


def load_anchor_sentences():
    with open(os.path.join(DATA_DIR, "anchor_sentences.csv"), encoding="utf-8") as f:
        return {r["anchor"]: r["sentence"] for r in csv.DictReader(f)}


def load_d_en(safe, layer):
    path = os.path.join(RESULTS_DIR, f"d_en_{safe}.csv")
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) == layer:
                out[(r["word"], r["lang"])] = float(r["d_en"])
    return out


# ── model helpers ─────────────────────────────────────────────────────────────

def find_target_indices(tokens, word):
    first = word.split()[0].lower()
    idx = [i for i, t in enumerate(tokens)
           if first in t.lower().replace("##", "").replace("▁", "").replace("Ġ", "")]
    return idx or list(range(1, len(tokens) - 1))


def word_token_states(model, tok, sentence, word, device):
    """Mean hidden state of `word`'s tokens at each output layer. {layer0idx: vec}."""
    import torch
    enc = tok(sentence, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    toks = tok.convert_ids_to_tokens(enc["input_ids"][0])
    idx = find_target_indices(toks, word)
    return {l: out.hidden_states[l + 1][0, idx, :].mean(0).float().cpu().numpy()
            for l in OUTPUT_LAYERS}


def compute_directions(model, tok, words, controls, sents, anc_sents, device):
    """
    Per output-layer unit 'anchor direction' = normalized mean over untranslatables
    of (word_state - anchor_state). Steering +this moves words away from anchors
    (reduces flattening).

    Also returns the PROBE control direction: the untranslatable-vs-CONTROL
    category axis at L26 (the ~84-degree direction from the held-out probe),
    orthogonalized against the L26 anchor direction so it is a clean specificity
    control -- a *meaningful* direction (it separates the word types) that is
    nonetheless NOT the anchor/flattening axis and so should not move d_en.
    `controls` are control-category word dicts.
    """
    diffs = {l: [] for l in OUTPUT_LAYERS}
    untr_states, ctrl_states = [], []
    for w in words:
        ws = sents.get((w["word"], w["lang"]), [])
        a_sent = anc_sents.get(w["anchor"])
        if not ws or not a_sent:
            continue
        wst = word_token_states(model, tok, ws[0], w["word"], device)
        ast = word_token_states(model, tok, a_sent, w["anchor"], device)
        for l in OUTPUT_LAYERS:
            diffs[l].append(wst[l] - ast[l])
        untr_states.append(wst[PROBE_LAYER])
    for w in controls:
        ws = sents.get((w["word"], w["lang"]), [])
        if not ws:
            continue
        ctrl_states.append(word_token_states(model, tok, ws[0], w["word"], device)[PROBE_LAYER])

    dirs = {}
    for l in OUTPUT_LAYERS:
        v = np.mean(diffs[l], axis=0)
        dirs[l] = v / (np.linalg.norm(v) + 1e-8)

    # category probe at L26: untranslatable words (1) vs control words (0)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = np.array(untr_states + ctrl_states)
    y = np.array([1] * len(untr_states) + [0] * len(ctrl_states))
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X), y)
    probe = clf.coef_[0] / (sc.scale_ + 1e-8)
    probe = probe / (np.linalg.norm(probe) + 1e-8)
    # orthogonalize against the L26 anchor direction -> guaranteed specificity control
    a = dirs[PROBE_LAYER]
    probe = probe - (probe @ a) * a
    probe = probe / (np.linalg.norm(probe) + 1e-8)
    print(f"  |cos(probe_control, anchor)| after orthogonalization = "
          f"{abs(float(probe @ a)):.3f}")
    return dirs, probe


# ── steering ──────────────────────────────────────────────────────────────────

def make_steer_hooks(model, dirs, probe, alpha, mode, device, rng):
    """Register forward hooks on output layers; return handles. alpha = fraction of
    residual norm to add along the chosen direction at every position."""
    import torch
    handles = []
    rand = {l: rng.standard_normal(dirs[l].shape).astype(np.float32) for l in OUTPUT_LAYERS}
    for l in OUTPUT_LAYERS:
        if mode == "anti_flatten":
            v = dirs[l]
        elif mode == "pro_flatten":
            v = -dirs[l]
        elif mode == "random":
            v = rand[l] / (np.linalg.norm(rand[l]) + 1e-8)
        elif mode == "probe":
            v = probe              # same probe dir at all layers (near-orthogonal control)
        else:
            v = np.zeros_like(dirs[l])
        vt = torch.tensor(v, dtype=model.dtype, device=device)

        def hook(mod, inp, out, vt=vt):
            h = out[0] if isinstance(out, tuple) else out
            scale = alpha * h.norm(dim=-1, keepdim=True) / (vt.norm() + 1e-8)
            h = h + scale * vt
            return (h,) + out[1:] if isinstance(out, tuple) else h
        handles.append(model.model.layers[l].register_forward_hook(hook))
    return handles


def measure_d_en(model, tok, sentence, word, anchor_state_l26, device):
    """d_en at L26 for the (possibly steered) word representation vs unsteered anchor."""
    wst = word_token_states(model, tok, sentence, word, device)[PROBE_LAYER]
    a = anchor_state_l26
    cos = float(np.dot(wst, a) / ((np.linalg.norm(wst) + 1e-8) * (np.linalg.norm(a) + 1e-8)))
    return 1.0 - cos


# ── steer-gen mode ────────────────────────────────────────────────────────────

def steer_gen(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    device = "cuda"
    print(f"[mediation] loading {GEN_MODEL}")
    tok = AutoTokenizer.from_pretrained(GEN_MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        GEN_MODEL, local_files_only=True, torch_dtype=torch.bfloat16, device_map={"": 0}).eval()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    words = load_untranslatables(limit=args.limit)
    controls = load_controls()
    sents = load_sentences(); anc_sents = load_anchor_sentences()

    # Held-out steering test (reviewer #3): build the steering axis from a TRAIN
    # split of untranslatables and evaluate the native-rate flip on disjoint
    # HELD-OUT words. If anti_flatten still flips words never used to fit the
    # axis, the steering generalizes and is not an in-sample artifact.
    axis_words = words
    hf = getattr(args, "holdout_frac", 0.0) or 0.0
    if hf > 0:
        rng_split = np.random.default_rng(getattr(args, "seed", 0))
        perm = rng_split.permutation(len(words))
        n_test = max(1, int(round(hf * len(words))))
        test_idx = set(perm[:n_test].tolist())
        axis_words = [w for i, w in enumerate(words) if i not in test_idx]
        words = [w for i, w in enumerate(words) if i in test_idx]
        print(f"[mediation] HELD-OUT: axis from {len(axis_words)} train words, "
              f"generating on {len(words)} disjoint held-out words (seed {getattr(args,'seed',0)})")
    print(f"[mediation] {len(axis_words)} axis untranslatables, {len(controls)} controls; "
          f"computing steering directions...")
    dirs, probe = compute_directions(model, tok, axis_words, controls, sents, anc_sents, device)

    # precompute unsteered L26 anchor states (reference for d_en)
    anchor_l26 = {}
    for w in words:
        a_sent = anc_sents.get(w["anchor"])
        if a_sent:
            anchor_l26[w["anchor"]] = word_token_states(
                model, tok, a_sent, w["anchor"], device)[PROBE_LAYER]

    rng = np.random.default_rng(0)
    conditions = [("baseline", 0.0)]
    for a in args.alphas:
        if a == 0:
            continue
        conditions += [("anti_flatten", a), ("pro_flatten", a),
                       ("random", a), ("probe", a)]

    # Word-sharding: directions are computed on the FULL word set above (identical
    # axis across shards); only generation is sliced. words[k::N] gives shard k.
    n_shards = getattr(args, "n_shards", 1) or 1
    shard = getattr(args, "shard", 0) or 0
    gen_words = words[shard::n_shards] if n_shards > 1 else words

    # Resume: skip words that already have a COMPLETE set of conditions in the
    # given jsonl (incomplete words from a killed run get regenerated).
    done = set()
    resume = getattr(args, "resume", None)
    if resume and os.path.exists(resume):
        from collections import Counter
        c = Counter()
        for line in open(resume, encoding="utf-8"):
            r = json.loads(line)
            c[(r["lang"], r["word"])] += 1
        done = {k for k, v in c.items() if v >= len(conditions)}
        gen_words = [w for w in gen_words if (w["lang"], w["word"]) not in done]
        print(f"[mediation] resume: {len(done)} complete words skipped; "
              f"{len(gen_words)} remain in shard {shard}/{n_shards}")

    out_path = os.path.join(RESULTS_DIR, f"mediation_gen_{args.tag}.jsonl")
    n = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for w in gen_words:
            ws = sents.get((w["word"], w["lang"]), [])
            if not ws or w["anchor"] not in anchor_l26:
                continue
            prompt = NATIVE_PROMPT_EN.format(w=w["word"], lang=LANG_NAME[w["lang"]])
            msgs = [{"role": "user", "content": prompt}]
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True).to(device)
            plen = enc["input_ids"].shape[1]
            for mode, alpha in conditions:
                handles = make_steer_hooks(model, dirs, probe, alpha, mode, device, rng) \
                    if alpha > 0 else []
                try:
                    d_en = measure_d_en(model, tok, ws[0], w["word"],
                                        anchor_l26[w["anchor"]], device)
                    with torch.no_grad():
                        gen_ids = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                                                 do_sample=False, pad_token_id=tok.pad_token_id)
                    gen = tok.decode(gen_ids[0, plen:], skip_special_tokens=True).strip()
                finally:
                    for h in handles:
                        h.remove()
                fout.write(json.dumps({
                    "word": w["word"], "lang": w["lang"], "anchor": w["anchor"],
                    "category": "untranslatable", "condition": "native",
                    "steer_mode": mode, "alpha": alpha,
                    "d_en_l26": round(d_en, 6), "generation": gen,
                    "generator": args.tag,
                }, ensure_ascii=False) + "\n")
                fout.flush(); n += 1
            print(f"  {w['lang']}/{w['word']}: baseline d_en={d_en:.3f}", flush=True)
    print(f"[mediation] wrote {n} steered generations -> {out_path}")
    print(f"Next: python src/cultural_fidelity_judge.py --gen-tag {args.tag}")


# ── mediate mode ──────────────────────────────────────────────────────────────

def detect_native_rate(rows):
    """For a list of generation rows, fraction whose detected language == word lang
    (vs English). Returns (p_native, p_english, n)."""
    try:
        from langdetect import detect, DetectorFactory
        DetectorFactory.seed = 0
    except Exception:
        return (float("nan"), float("nan"), 0)
    nat = eng = tot = 0
    for r in rows:
        g = r["generation"].strip()
        if len(g) < 15:
            continue
        try:
            d = detect(g)
        except Exception:
            continue
        tot += 1
        if d == r["lang"]:
            nat += 1
        elif d == "en":
            eng += 1
    return (nat / tot if tot else float("nan"),
            eng / tot if tot else float("nan"), tot)


def mediate(args):
    from scipy import stats as sc
    from collections import defaultdict as _dd
    gen = {}
    gpath = os.path.join(RESULTS_DIR, f"mediation_gen_{args.tag}.jsonl")
    gen_rows_all = []
    with open(gpath, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gen[(r["word"], r["lang"], r["steer_mode"], r["alpha"])] = r
            gen_rows_all.append(r)

    # ---- Outcome 1: response-language switch (automatic, no judge needed) ----
    print(f"\n{'='*64}\nOutcome 1: response language switch (English -> native)\n{'='*64}")
    by_cond = _dd(list)
    for r in gen_rows_all:
        by_cond[(r["steer_mode"], r["alpha"])].append(r)
    base_rows = by_cond.get(("baseline", 0.0), [])
    bn, be, btot = detect_native_rate(base_rows)
    print(f"  {'baseline':>13s}        P(native)={bn:.2f}  P(english)={be:.2f}  n={btot}")
    for (mode, alpha), rows in sorted(by_cond.items()):
        if mode == "baseline" or alpha == 0:
            continue
        pn, pe, tot = detect_native_rate(rows)
        print(f"  {mode:>13s} a={alpha:<4}  P(native)={pn:.2f}  P(english)={pe:.2f}  "
              f"n={tot}   ΔP(native)={pn - bn:+.2f}")
    print("  expect: anti_flatten raises P(native); random & probe (orthogonal) do not.")

    # ---- Outcome 2: cultural fidelity (needs the judge; skip if not yet run) ----
    jpath = os.path.join(RESULTS_DIR, f"cultural_judge_{args.tag}.csv")
    if not os.path.exists(jpath):
        print(f"\n[fidelity outcome skipped: judge {jpath} not found. "
              f"Run: sbatch scripts/cultural_fidelity_judge.sh {args.tag}]")
        return
    fid = {}
    with open(jpath, encoding="utf-8") as f:
        rdr = list(csv.DictReader(f))
    # judge CSV rows are in the same order as generations; align by index
    with open(gpath, encoding="utf-8") as f:
        gen_rows = [json.loads(l) for l in f]
    for gr, jr in zip(gen_rows, rdr):
        if jr["raw_ok"] == "1":
            fid[(gr["word"], gr["lang"], gr["steer_mode"], gr["alpha"])] = float(jr["cultural_fidelity"])

    # baseline per word
    base = {(w, l): (g["d_en_l26"], fid.get((w, l, "baseline", 0.0)))
            for (w, l, m, a), g in gen.items() if m == "baseline"}

    print(f"\n{'='*64}\nCausal mediation: steering output-prep flattening\n{'='*64}")
    print(f"{'condition':>13s}  {'n':>3s}  {'Δd_en(M)':>9s}  {'Δfidelity(Y)':>12s}  "
          f"{'corr(ΔM,ΔY)':>12s}")
    for mode in ("anti_flatten", "pro_flatten", "random", "probe"):
        dM, dY = [], []
        for (w, l, m, a), g in gen.items():
            if m != mode or a == 0:
                continue
            b = base.get((w, l))
            f_steer = fid.get((w, l, m, a))
            if not b or b[1] is None or f_steer is None:
                continue
            dM.append(g["d_en_l26"] - b[0])
            dY.append(f_steer - b[1])
        if len(dM) < 5:
            print(f"{mode:>13s}  n={len(dM)} (too few)")
            continue
        r, p = sc.spearmanr(dM, dY)
        print(f"{mode:>13s}  {len(dM):>3d}  {np.mean(dM):>+9.4f}  {np.mean(dY):>+12.3f}  "
              f"{r:>+7.3f}(p={p:.3f})")
    print("\nPredicted: anti_flatten raises BOTH M and Y; pro_flatten lowers both;\n"
          "random/probe (matched norm) move neither. A positive corr(ΔM,ΔY) pooled\n"
          "across doses = d_en is the causal mediator of the behavioral change.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    g = sub.add_parser("steer-gen")
    g.add_argument("--limit", type=int, default=40)
    # alpha = per-layer fraction of the residual norm added along the unit direction
    # (applied at each of L21..L31, so effects compound; keep small).
    g.add_argument("--alphas", type=float, nargs="+", default=[0, 0.02, 0.04])
    g.add_argument("--max-new-tokens", type=int, default=160)
    g.add_argument("--tag", default=GEN_TAG)
    g.add_argument("--shard", type=int, default=0, help="this shard index (0-based)")
    g.add_argument("--n-shards", type=int, default=1, help="total number of word shards")
    g.add_argument("--resume", default=None, help="jsonl of already-done words to skip")
    g.add_argument("--holdout-frac", type=float, default=0.0,
                   help="fraction of words held out for generation; axis fit on the rest")
    g.add_argument("--seed", type=int, default=0, help="held-out split seed")
    m = sub.add_parser("mediate")
    m.add_argument("--tag", default=GEN_TAG)
    args = ap.parse_args()
    if args.mode == "steer-gen":
        steer_gen(args)
    else:
        mediate(args)


if __name__ == "__main__":
    main()
