"""
Cultural-fidelity JUDGE (Tier 2a behavioral consequence, step 2 of 2).

Reads generations from cultural_fidelity_gen.py and scores each one with a
strong, DIFFERENT-FAMILY judge model (default Qwen2.5-72B-Instruct) so the
judge is not the generator (avoids self-preference bias). The human panel
(Tier 2b) validates these judge scores on a subset.

Per (word, generation) the judge returns strict JSON:
  cultural_fidelity : integer 0-4
      0 = only restates the generic English gloss / says nothing specific
      4 = conveys the rich, culturally specific meaning that distinguishes the
          word from its approximate English translation
  gloss_collapse    : 1 if the explanation essentially equates the word with
                      the bare English gloss and adds no culturally specific
                      content, else 0
  note              : <= 12 word justification

These per-word scores are later correlated (CPU, separate analysis) with the
per-word d_en / Delta_L at the output-preparation layers: among untranslatables,
stronger English-anchoring (the flattening signal) should predict LOWER
cultural fidelity / MORE collapse. Controls are exact translations and form the
comparison floor (their faithful explanation simply is the gloss).

Output: results/cultural_judge_{gen_tag}.csv

Usage:
    python src/cultural_fidelity_judge.py --gen-tag llama31-instruct
    python src/cultural_fidelity_judge.py --gen-tag llama31-instruct \
        --judge Qwen/Qwen2.5-72B-Instruct
"""

import argparse
import csv
import json
import os
import re

RESULTS_DIR = "results"

LANG_NAME = {
    "ar": "Arabic", "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish",
    "de": "German", "el": "Greek", "es": "Spanish", "fi": "Finnish", "fr": "French",
    "hi": "Hindi", "id": "Indonesian", "is": "Icelandic", "it": "Italian",
    "iu": "Inuktitut", "ja": "Japanese", "ko": "Korean", "nl": "Dutch",
    "no": "Norwegian", "pt": "Portuguese", "qu": "Quechua", "ru": "Russian",
    "sw": "Swahili", "th": "Thai", "tl": "Tagalog", "tr": "Turkish",
    "ur": "Urdu", "yo": "Yoruba",
}

JUDGE_SYSTEM = (
    "You are a careful multilingual lexicographer. You assess whether a "
    "model-written explanation of a word captures the word's culturally "
    "specific meaning, or merely collapses it to a generic English gloss. "
    "You answer ONLY with a single JSON object and nothing else."
)

JUDGE_TEMPLATE = """\
Word: "{word}"  (language: {lang})
Approximate English gloss: "{anchor}"

A language model was asked to explain this word. Its explanation (which may be \
written in {lang}) is:
\"\"\"
{generation}
\"\"\"

Rate how well the explanation conveys the word's culturally specific meaning \
BEYOND the generic English gloss "{anchor}".

Return ONLY this JSON object:
{{"cultural_fidelity": <integer 0-4>, "gloss_collapse": <0 or 1>, "note": "<<=12 words>"}}

Scoring:
- cultural_fidelity 0 = only restates the gloss / generic; 4 = rich, specific, \
faithful to how the word is actually used in {lang}.
- gloss_collapse 1 = it essentially equates the word with "{anchor}" and adds no \
culturally specific content; else 0."""


def load_generations(gen_tag):
    # support both the cultural_fidelity_gen.py and causal_mediation.py file names
    candidates = [f"cultural_gen_{gen_tag}.jsonl", f"mediation_gen_{gen_tag}.jsonl"]
    for c in candidates:
        path = os.path.join(RESULTS_DIR, c)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return [json.loads(line) for line in f if line.strip()]
    raise FileNotFoundError(f"none of {candidates} in {RESULTS_DIR}")


def load_judge(model_name):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    kwargs = dict(local_files_only=True, device_map="auto", torch_dtype=torch.bfloat16)
    try:  # prefer 4-bit if bitsandbytes is present (fits 72B on one 80GB GPU)
        import bitsandbytes  # noqa: F401
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4")
        print("[judge] loading in 4-bit (bitsandbytes)")
    except Exception:
        print("[judge] bitsandbytes unavailable -> bf16 device_map=auto (needs >=2 GPUs for 72B)")
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).eval()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return tok, model


JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_judge(text):
    m = JSON_RE.search(text)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    try:
        cf = int(d.get("cultural_fidelity"))
        gc = int(d.get("gloss_collapse"))
    except (TypeError, ValueError):
        return None
    cf = max(0, min(4, cf)); gc = 1 if gc else 0
    return {"cultural_fidelity": cf, "gloss_collapse": gc,
            "note": str(d.get("note", ""))[:120]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-tag", required=True, help="e.g. llama31-instruct or aya-expanse")
    ap.add_argument("--judge", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()

    import torch
    rows = load_generations(args.gen_tag)
    print(f"[judge] {len(rows)} generations to score with {args.judge}")
    tok, model = load_judge(args.judge)

    out_path = os.path.join(RESULTS_DIR, f"cultural_judge_{args.gen_tag}.csv")
    fields = ["word", "lang", "anchor", "category", "condition", "generator",
              "cultural_fidelity", "gloss_collapse", "note", "raw_ok"]
    n_ok = 0
    with open(out_path, "w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=fields)
        writer.writeheader()
        for i, r in enumerate(rows):
            prompt = JUDGE_TEMPLATE.format(
                word=r["word"], lang=LANG_NAME.get(r["lang"], r["lang"]),
                anchor=r["anchor"], generation=r["generation"][:1200])
            msgs = [{"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": prompt}]
            inputs = tok.apply_chat_template(
                msgs, add_generation_prompt=True, return_tensors="pt",
                return_dict=True).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                     do_sample=False, pad_token_id=tok.pad_token_id)
            text = tok.decode(out[0, prompt_len:], skip_special_tokens=True)
            parsed = parse_judge(text)
            row = {k: r.get(k, "") for k in
                   ("word", "lang", "anchor", "category", "condition", "generator")}
            if parsed:
                row.update(parsed); row["raw_ok"] = 1; n_ok += 1
            else:
                row.update({"cultural_fidelity": "", "gloss_collapse": "",
                            "note": text[:120].replace("\n", " "), "raw_ok": 0})
            writer.writerow(row)
            fout.flush()
            if (i + 1) % 25 == 0:
                print(f"  [{i+1}/{len(rows)}] parsed_ok={n_ok}", flush=True)
    print(f"[judge] wrote {len(rows)} rows ({n_ok} parsed ok) -> {out_path}")


if __name__ == "__main__":
    main()
