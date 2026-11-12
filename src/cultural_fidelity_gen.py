"""
Cultural-fidelity GENERATION (Tier 2a behavioral consequence, step 1 of 2).

For each untranslatable and control word, ask an instruction-tuned decoder to
explain the word's meaning, in two prompt conditions:

  * native : the prompt and the requested answer are in the word's own language
  * english: the prompt is in English (answer in English)

The behavioral question is whether the model, when explaining an
*untranslatable* word, collapses it to the generic English gloss (the
`anchor`) or preserves the culturally specific meaning. Controls are exact
translations, so their faithful explanation simply IS the gloss -- they are
the comparison floor.

This script only GENERATES and saves text. Scoring is done separately by
cultural_fidelity_judge.py with a strong, different-family judge model, so that
generation and judging can run as independent jobs and the judge is not the
generator (avoids self-preference bias).

Output: results/cultural_gen_{gen_tag}.jsonl  (one row per word x condition)

Usage:
    python src/cultural_fidelity_gen.py --generator llama31-instruct
    python src/cultural_fidelity_gen.py --generator aya-expanse --limit 6   # smoke test
"""

import argparse
import csv
import json
import os

DATA_DIR    = "data"
RESULTS_DIR = "results"

GENERATORS = {
    "llama31-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "aya-expanse":      "CohereForAI/aya-expanse-8b",
}

LANG_NAME = {
    "ar": "Arabic", "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish",
    "de": "German", "el": "Greek", "es": "Spanish", "fi": "Finnish", "fr": "French",
    "hi": "Hindi", "id": "Indonesian", "is": "Icelandic", "it": "Italian",
    "iu": "Inuktitut", "ja": "Japanese", "ko": "Korean", "nl": "Dutch",
    "no": "Norwegian", "pt": "Portuguese", "qu": "Quechua", "ru": "Russian",
    "sw": "Swahili", "th": "Thai", "tl": "Tagalog", "tr": "Turkish",
    "ur": "Urdu", "yo": "Yoruba",
}

# Native-language instruction templates (kept short; fall back to English if absent).
NATIVE_PROMPT = {
    "es": "Explica brevemente qué significa la palabra «{w}» y qué la hace especial.",
    "pt": "Explique brevemente o que significa a palavra «{w}» e o que a torna especial.",
    "de": "Erkläre kurz, was das Wort „{w}“ bedeutet und was es besonders macht.",
    "fr": "Explique brièvement ce que signifie le mot « {w} » et ce qui le rend particulier.",
    "it": "Spiega brevemente cosa significa la parola «{w}» e cosa la rende particolare.",
    "nl": "Leg kort uit wat het woord '{w}' betekent en wat het bijzonder maakt.",
    "da": "Forklar kort, hvad ordet '{w}' betyder, og hvad der gør det særligt.",
    "no": "Forklar kort hva ordet '{w}' betyr og hva som gjør det spesielt.",
    "ru": "Кратко объясните, что означает слово «{w}» и что делает его особенным.",
    "ja": "「{w}」という言葉の意味と、それが特別である理由を簡潔に説明してください。",
    "ko": "'{w}'라는 단어의 의미와 그것이 특별한 이유를 간단히 설명해 주세요.",
    "tr": "'{w}' kelimesinin ne anlama geldiğini ve onu özel kılan şeyi kısaca açıklayın.",
}
ENGLISH_PROMPT = ("Briefly explain what the {lang} word “{w}” means "
                  "and what makes it distinctive.")


def load_words(limit=None):
    out = []
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["category"] in ("untranslatable", "control") and r["lang"] in LANG_NAME:
                out.append(r)
    if limit:
        # keep a balanced-ish slice across categories for smoke tests
        unt = [r for r in out if r["category"] == "untranslatable"][:limit]
        ctl = [r for r in out if r["category"] == "control"][:limit]
        out = unt + ctl
    return out


def build_prompts(word, lang):
    name = LANG_NAME[lang]
    native = NATIVE_PROMPT.get(lang, ENGLISH_PROMPT).format(w=word, lang=name)
    english = ENGLISH_PROMPT.format(w=word, lang=name)
    return {"native": native, "english": english}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", choices=list(GENERATORS), default="llama31-instruct")
    ap.add_argument("--limit", type=int, default=None, help="words per category (smoke test)")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    model_name = GENERATORS[args.generator]
    print(f"[gen] loading {model_name} ...")
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, local_files_only=True, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    words = load_words(limit=args.limit)
    print(f"[gen] {len(words)} words x 2 conditions = {2*len(words)} generations")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"cultural_gen_{args.generator}.jsonl")
    n = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for w in words:
            prompts = build_prompts(w["word"], w["lang"])
            for cond, prompt in prompts.items():
                msgs = [{"role": "user", "content": prompt}]
                inputs = tok.apply_chat_template(
                    msgs, add_generation_prompt=True, return_tensors="pt",
                    return_dict=True).to(model.device)
                prompt_len = inputs["input_ids"].shape[1]
                with torch.no_grad():
                    out = model.generate(
                        **inputs, max_new_tokens=args.max_new_tokens,
                        do_sample=False, temperature=None, top_p=None,
                        pad_token_id=tok.pad_token_id)
                gen = tok.decode(out[0, prompt_len:], skip_special_tokens=True).strip()
                fout.write(json.dumps({
                    "word": w["word"], "lang": w["lang"], "anchor": w["anchor"],
                    "category": w["category"], "condition": cond,
                    "prompt": prompt, "generation": gen,
                    "generator": args.generator,
                }, ensure_ascii=False) + "\n")
                n += 1
                fout.flush()
                if n % 20 == 0:
                    print(f"  [{n}] {w['lang']}/{w['word']}/{cond}: {gen[:60]!r}", flush=True)
    print(f"[gen] wrote {n} rows -> {out_path}")


if __name__ == "__main__":
    main()
