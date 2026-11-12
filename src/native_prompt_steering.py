"""
Native-language prompt steering test (GLM-5.3 round-3, P2).

The current steering experiment uses English prompts ("Explain the Portuguese word
saudade..."), where an English response is prompt-consistent. The so-what reviewer
asks: does the model default to English even on *native-language* prompts? If yes,
does anti-flatten steering correct that failure?

This script prompts the model in the word's own language and measures:
  (baseline)    default response language on native-language prompts
  (anti_flatten) response language under anti-flatten steering

A non-trivial baseline English-default rate on native prompts would convert the
effect from "output-language control under an English prompt" into "correction of
a genuine multilingual failure mode."

Usage (GPU, A100 ~30 min):
    python src/native_prompt_steering.py [--alpha FLOAT] [--limit N]

Output:
    results/native_prompt_steering.json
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
OUTPUT_LAYERS = list(range(20, 31))
ALPHA_DEFAULT = 0.04
MAX_NEW_TOKENS = 80

# Native-language prompt templates (token-glossed, matches the English prompt structure)
NATIVE_PROMPT = {
    "pt": 'Explique brevemente o que significa a palavra "{word}" em português e o que a torna especial.',
    "de": 'Erkläre kurz, was das deutsche Wort "{word}" bedeutet und was es besonders macht.',
    "fr": 'Explique brièvement ce que signifie le mot français "{word}" et ce qui le rend unique.',
    "es": 'Explica brevemente qué significa la palabra española "{word}" y qué la hace especial.',
    "fi": 'Selitä lyhyesti, mitä suomen kielen sana "{word}" tarkoittaa ja mikä tekee siitä erityisen.',
    "da": 'Forklar kort, hvad det danske ord "{word}" betyder, og hvad der gør det særligt.',
    "nl": 'Leg kort uit wat het Nederlandse woord "{word}" betekent en wat het bijzonder maakt.',
    "no": 'Forklar kort hva det norske ordet "{word}" betyr, og hva som gjør det spesielt.',
    "sv": 'Förklara kort vad det svenska ordet "{word}" betyder och vad som gör det speciellt.',
    "it": 'Spiega brevemente cosa significa la parola italiana "{word}" e cosa la rende speciale.',
    "ca": 'Explica breument què significa la paraula catalana "{word}" i el que la fa especial.',
    "cs": 'Stručně vysvětli, co znamená české slovo "{word}" a co ho dělá výjimečným.',
    "is": 'Skýrðu stuttlega hvað íslenska orðið "{word}" þýðir og hvað gerir það sérstakt.',
    "cy": 'Eglura\'n fyr beth mae\'r gair Cymraeg "{word}" yn ei olygu a\'i arbenigrwydd.',
    "tr": '"{word}" Türkçe kelimesinin ne anlama geldiğini ve onu özel yapan şeyi kısaca açıkla.',
    "ru": 'Кратко объясни, что означает русское слово "{word}" и что делает его особенным.',
    "ar": 'اشرح باختصار ما يعنيه الكلمة العربية "{word}" وما الذي يجعلها مميزة.',
    "ja": '日本語の言葉「{word}」の意味と特別な点を簡潔に説明してください。',
    "ko": '한국어 단어 "{word}"의 의미와 특별한 점을 간단히 설명해 주세요.',
    "hi": '"{word}" हिन्दी शब्द का अर्थ और इसे विशेष बनाने वाली बात संक्षेप में बताइए।',
    "ur": '"{word}" اردو لفظ کا مطلب اور اسے خاص بنانے والی بات مختصراً بیان کریں۔',
    "th": 'อธิบายสั้นๆ ว่าคำภาษาไทย "{word}" หมายความว่าอะไร และสิ่งที่ทำให้มันพิเศษ',
    "id": 'Jelaskan secara singkat apa arti kata bahasa Indonesia "{word}" dan apa yang membuatnya istimewa.',
    "tl": 'Ipaliwanag nang maikli ang kahulugan ng salitang Filipino na "{word}" at ang nagpapaespesyal dito.',
    "sw": 'Eleza kwa ufupi maana ya neno la Kiswahili "{word}" na kinachokifanya kuwa cha kipekee.',
    "yo": 'Ṣàlàyé ní ẹ̀rọ ohun tí ọ̀rọ̀ Yorùbá "{word}" túmọ̀ sí àti ohun tó mú kó ṣe pàtàkì.',
    "qu": 'Tʼaqwin sutimpi willaway "{word}" qhichwa simipi imaynan kashan imaptinchus anchata riqsisqa kasqanmanta.',
    "iu": 'Uqaqtiit "{word}" inuktitut uqausiit qanoq isumaqtait uqauyuq taimaaluunniit.',
    "am": '"{word}" የአማርኛ ቃሉ ምን ማለት እንደሆነ እና ምን ይልዩ እንደሚያደርጉ አጭር ማብራሪያ ስጡ።',
    "el": 'Εξήγησε σύντομα τι σημαίνει η ελληνική λέξη "{word}" και τι τη κάνει ιδιαίτερη.',
}

ENGLISH_PROMPT = 'Briefly explain what the {lang_name} word "{word}" means and what makes it distinctive.'

LANG_NAME = {
    "ar": "Arabic", "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish",
    "de": "German", "el": "Greek", "es": "Spanish", "fi": "Finnish", "fr": "French",
    "hi": "Hindi", "id": "Indonesian", "is": "Icelandic", "it": "Italian",
    "iu": "Inuktitut", "ja": "Japanese", "ko": "Korean", "nl": "Dutch",
    "no": "Norwegian", "pt": "Portuguese", "qu": "Quechua", "ru": "Russian",
    "sw": "Swahili", "tl": "Tagalog", "th": "Thai", "tr": "Turkish",
    "ur": "Urdu", "yo": "Yoruba", "am": "Amharic", "el": "Greek",
}


def load_data(limit=None):
    words = []
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["category"] == "untranslatable":
                words.append(r)
    controls = []
    with open(os.path.join(DATA_DIR, "words.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["category"] == "control":
                controls.append(r)
    if limit:
        words = words[:limit]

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


def build_untr_axis(model, tok, words, sents, anc_sents, device):
    diffs = {l: [] for l in OUTPUT_LAYERS}
    for w in words:
        ws_list = sents.get((w["word"], w["lang"]), [])
        anc_sent = anc_sents.get(w["anchor"])
        if not ws_list or not anc_sent:
            continue
        w_st = word_state(model, tok, ws_list[0], w["word"], device, OUTPUT_LAYERS)
        a_st = word_state(model, tok, anc_sent, w["anchor"], device, OUTPUT_LAYERS)
        for l in OUTPUT_LAYERS:
            diffs[l].append(w_st[l] - a_st[l])
    axis = {}
    for l in OUTPUT_LAYERS:
        if diffs[l]:
            v = np.mean(diffs[l], axis=0)
            axis[l] = (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)
        else:
            axis[l] = np.zeros(1, dtype=np.float32)
    return axis


def make_hooks(model, axis, alpha, device):
    import torch
    handles = []
    for l in OUTPUT_LAYERS:
        if l not in axis:
            continue
        vt = torch.tensor(axis[l], dtype=model.dtype, device=device)

        def hook(mod, inp, out, vt=vt, alpha=alpha):
            h = out[0] if isinstance(out, tuple) else out
            scale = alpha * h.norm(dim=-1, keepdim=True) / (vt.norm() + 1e-8)
            h = h + scale * vt
            return (h,) + out[1:] if isinstance(out, tuple) else h
        handles.append(model.model.layers[l].register_forward_hook(hook))
    return handles


def generate_and_detect(model, tok, prompt, word, lang, axis, alpha, device):
    import torch
    try:
        from langdetect import detect, DetectorFactory
        DetectorFactory.seed = 0
    except ImportError:
        detect = lambda x: "und"

    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=200).to(device)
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
    return {"word": word, "lang": lang, "detected": detected,
            "is_native": detected == lang, "text": text[:200]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=ALPHA_DEFAULT)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    words, controls, sents, anc_sents = load_data(limit=args.limit)
    # Filter to words that have a native prompt template
    words_with_prompt = [w for w in words if w["lang"] in NATIVE_PROMPT]
    print(f"Words with native prompt: {len(words_with_prompt)}/{len(words)}")

    if args.dry_run:
        for w in words_with_prompt[:3]:
            p = NATIVE_PROMPT[w["lang"]].format(word=w["word"])
            print(f"  [{w['lang']}] {p}")
        print("Dry run done.")
        return

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(GEN_MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        GEN_MODEL, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map={"": 0},
    ).eval()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    print("Building anti-flatten axis ...")
    untr_axis = build_untr_axis(model, tok, words, sents, anc_sents, device)
    null_axis = {l: np.zeros_like(v) for l, v in untr_axis.items()}

    print("\n=== Testing native-language prompts ===")
    native_baseline, native_steered = [], []
    for w in words_with_prompt:
        native_p = NATIVE_PROMPT[w["lang"]].format(word=w["word"])
        r_base = generate_and_detect(model, tok, native_p, w["word"], w["lang"],
                                     null_axis, 0.0, device)
        r_steer = generate_and_detect(model, tok, native_p, w["word"], w["lang"],
                                      untr_axis, args.alpha, device)
        native_baseline.append(r_base)
        native_steered.append(r_steer)
        if len(native_baseline) % 10 == 0:
            rb = sum(r["is_native"] for r in native_baseline) / len(native_baseline)
            rs = sum(r["is_native"] for r in native_steered) / len(native_steered)
            print(f"  [{len(native_baseline)}/{len(words_with_prompt)}] "
                  f"baseline={rb:.2f} steered={rs:.2f}")

    print("\n=== English prompts for comparison ===")
    english_baseline, english_steered = [], []
    for w in words_with_prompt:
        en_p = ENGLISH_PROMPT.format(
            lang_name=LANG_NAME.get(w["lang"], w["lang"]), word=w["word"])
        r_base = generate_and_detect(model, tok, en_p, w["word"], w["lang"],
                                     null_axis, 0.0, device)
        r_steer = generate_and_detect(model, tok, en_p, w["word"], w["lang"],
                                      untr_axis, args.alpha, device)
        english_baseline.append(r_base)
        english_steered.append(r_steer)

    rate_nb  = sum(r["is_native"] for r in native_baseline)  / len(native_baseline)
    rate_ns  = sum(r["is_native"] for r in native_steered)   / len(native_steered)
    rate_eb  = sum(r["is_native"] for r in english_baseline) / len(english_baseline)
    rate_es  = sum(r["is_native"] for r in english_steered)  / len(english_steered)

    out = {
        "alpha": args.alpha,
        "n_words": len(words_with_prompt),
        "rates": {
            "native_prompt_baseline":  rate_nb,
            "native_prompt_steered":   rate_ns,
            "english_prompt_baseline": rate_eb,
            "english_prompt_steered":  rate_es,
        },
        "per_word": {
            "native_prompt_baseline":  native_baseline,
            "native_prompt_steered":   native_steered,
            "english_prompt_baseline": english_baseline,
            "english_prompt_steered":  english_steered,
        },
        "interpretation": (
            "If native_prompt_baseline is substantially below 1.0 (model defaults "
            "to English even on native-language prompts), and native_prompt_steered "
            "is higher, steering corrects a genuine failure mode. Compare with "
            "english_prompt rates to see added value beyond prompt-language cue."
        ),
    }

    out_path = os.path.join(RESULTS_DIR, "native_prompt_steering.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {out_path}")
    print("\nSUMMARY:")
    print(f"  Native prompt, no steering:  {rate_nb:.3f}  (failure mode rate = {1-rate_nb:.3f})")
    print(f"  Native prompt, steered:      {rate_ns:.3f}")
    print(f"  English prompt, no steering: {rate_eb:.3f}")
    print(f"  English prompt, steered:     {rate_es:.3f}")


if __name__ == "__main__":
    main()
