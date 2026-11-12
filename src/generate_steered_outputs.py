"""
Generate paired (unsteered / anti-flattened) cultural fidelity outputs for
human annotation.

This is a thin wrapper over causal_mediation.steer_gen().  It runs only the two
conditions needed for A/B evaluation:
  baseline      (alpha = 0)
  anti_flatten  (alpha = 0.04, the validated dose)

Output: results/cultural_gen_steered_llama31-instruct.jsonl
  Same schema as causal_mediation mediation_gen_*.jsonl so that
  human_annotation.py can consume it directly.

Run:
    python src/generate_steered_outputs.py [--limit N] [--dry-run]
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.causal_mediation import (
    GEN_MODEL,
    OUTPUT_LAYERS,
    PROBE_LAYER,
    LANG_NAME,
    NATIVE_PROMPT_EN,
    load_untranslatables,
    load_controls,
    load_sentences,
    load_anchor_sentences,
    compute_directions,
    make_steer_hooks,
    word_token_states,
    measure_d_en,
)

import json
import os
import numpy as np

RESULTS_DIR = ROOT / "results"
ALPHA = 0.04
OUTPUT_FILE = RESULTS_DIR / "cultural_gen_steered_llama31-instruct.jsonl"


def main(limit=None, dry_run=False):
    words = load_untranslatables(limit=limit)
    controls = load_controls()
    sents = load_sentences()
    anc_sents = load_anchor_sentences()

    print(f"Words: {len(words)}, Controls: {len(controls)}")
    if dry_run:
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

    print("Computing steering directions ...")
    dirs, probe = compute_directions(model, tok, words, controls, sents, anc_sents, device)

    anchor_l26 = {}
    for w in words:
        a_sent = anc_sents.get(w["anchor"])
        if a_sent:
            anchor_l26[w["anchor"]] = word_token_states(
                model, tok, a_sent, w["anchor"], device
            )[PROBE_LAYER]

    rng = np.random.default_rng(0)
    conditions = [("baseline", 0.0), ("anti_flatten", ALPHA)]

    RESULTS_DIR.mkdir(exist_ok=True)
    n = 0
    with open(OUTPUT_FILE, "w", encoding="utf-8") as fout:
        for w in words:
            ws = sents.get((w["word"], w["lang"]), [])
            if not ws or w["anchor"] not in anchor_l26:
                continue
            prompt = NATIVE_PROMPT_EN.format(w=w["word"], lang=LANG_NAME[w["lang"]])

            for mode, alpha in conditions:
                handles = (
                    make_steer_hooks(model, dirs, probe, alpha, mode, device, rng)
                    if alpha > 0 else []
                )
                try:
                    msgs = [{"role": "user", "content": prompt}]
                    inputs = tok.apply_chat_template(
                        msgs, add_generation_prompt=True,
                        return_tensors="pt", return_dict=True,
                    ).to(device)
                    prompt_len = inputs["input_ids"].shape[1]
                    with torch.no_grad():
                        out = model.generate(
                            **inputs, max_new_tokens=160,
                            do_sample=False, temperature=None, top_p=None,
                            pad_token_id=tok.pad_token_id,
                        )
                    gen = tok.decode(out[0, prompt_len:], skip_special_tokens=True).strip()
                    d_en_val = measure_d_en(
                        model, tok, ws[0], w["word"], anchor_l26[w["anchor"]], device
                    )
                finally:
                    for h in handles:
                        h.remove()

                fout.write(json.dumps({
                    "word": w["word"],
                    "lang": w["lang"],
                    "anchor": w["anchor"],
                    "category": w["category"],
                    "condition": mode,
                    "alpha": alpha,
                    "d_en_l26": d_en_val,
                    "prompt": prompt,
                    "generation": gen,
                }, ensure_ascii=False) + "\n")
                n += 1
                fout.flush()

            if n % 20 == 0:
                print(f"  {n} generations written", flush=True)

    print(f"Done. {n} rows -> {OUTPUT_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="Number of words per category (smoke test)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    main(limit=args.limit, dry_run=args.dry_run)
