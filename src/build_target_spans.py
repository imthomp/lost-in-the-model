"""
Build data/target_spans.csv: for every (word, sentence) the exact character span
of the target word in that sentence, so embedding extraction averages exactly the
word's own subword tokens (no whole-sentence fallback).

Rule: first case-insensitive (NFC, casefold) occurrence of the surface form.
The surface form is the headword itself when it occurs literally; otherwise it
comes from SURFACE below -- inflected forms, and native-script forms for words
stored romanized in words.csv. Every entry is hand-checked.

Fails loudly if any sentence has no locatable target.

Usage: python src/build_target_spans.py
"""
import csv
import os
import sys
import unicodedata

DATA = "data"

# (lang, word) -> surface form, or (lang, word, sent_idx) -> surface form
SURFACE = {
    # inflection / mutation
    ("cy", "cwtch", "0"): "gwtch",
    ("cy", "cynghanedd", "2"): "gynghanedd",
    ("fi", "talkoot", "0"): "talkoisiin",
    ("fi", "kalsarikännit", "0"): "kalsarikänneissä",
    ("fi", "yksinäisyys", "1"): "yksinäisyyttä",
    ("fi", "poronkusema", "1"): "poronkusemissa",
    ("fi", "hyppytyynytyydytys", "0"): "hyppytyynytyydytyksen",
    ("fr", "flâner", "2"): "flânait",
    ("ru", "душа", "0"): "душе",
    ("ru", "душа", "1"): "душой",
    ("ru", "белые ночи", "1"): "белых ночей",
    ("el", "φόβος", "2"): "φόβο",
    ("de", "siezen", "2"): "siezt",
    ("fr", "tutoyer", "0"): "tutoie",
    ("th", "ค่ะ", "1"): "คะ",
    # romanized headword -> native script
    ("am", "injera"): "ኢንጀራ",
    ("ko", "kimchi"): "김치",
    ("ar", "tarab"): "الطرب",
    ("ar", "ghurba"): "الغربة",
    ("ar", "ghurba", "2"): "غربته",
    ("ar", "sumud"): "الصمود",
    ("ar", "sumud", "1"): "صموده",
    ("hi", "jugaad"): "जुगाड़",
    ("hi", "maya"): "माया",
    ("hi", "lagan"): "लगन",
    ("el", "filotimo"): "φιλότιμο",
    ("el", "filotimo", "1"): "φιλότιμό",
    ("el", "meraki"): "μεράκι",
    ("el", "kefi"): "κέφι",
    ("th", "kreng-jai"): "เกรงใจ",
    ("th", "sanuk"): "สนุก",
    ("cs", "litost"): "lítost",
    ("ur", "goya"): "گویا",
    ("ur", "mehfil"): "محفل",
    ("yo", "ayo"): "ayọ̀",
}


def nfc(x):
    return unicodedata.normalize("NFC", x)


def locate(sentence, surface):
    """Return (start, end) of first case-insensitive occurrence, in the NFC sentence."""
    s, w = nfc(sentence), nfc(surface)
    wf = w.casefold()
    for i in range(len(s) - len(w) + 1):
        if s[i:i + len(w)].casefold() == wf:
            return i, i + len(w)
    return None


NO_SPACE = {"zh", "ja", "th", "ko"}  # Korean is spaced, but particles attach to nouns


def is_wordchar(c):
    return unicodedata.category(c)[0] in ("L", "M")


def widen(sentence, a, b, lang):
    """Extend a match to the whole orthographic word (space-delimited scripts only)."""
    if lang in NO_SPACE:
        return a, b
    s = nfc(sentence)
    while a > 0 and is_wordchar(s[a - 1]):
        a -= 1
    while b < len(s) and is_wordchar(s[b]):
        b += 1
    return a, b


def main():
    rows, missing = [], []
    sources = [("sentences", os.path.join(DATA, "sentences.csv")),
               ("chinese", os.path.join(DATA, "chinese_sentences.csv")),
               ("register", os.path.join(DATA, "register_sentences.csv"))]
    for src, path in sources:
        for r in csv.DictReader(open(path, encoding="utf-8")):
            assert None not in r, f"{path}: unquoted comma in row {r}"
            w, lg, si = r["word"], r["lang"], r["sent_idx"]
            surface = SURFACE.get((lg, w, si)) or SURFACE.get((lg, w)) or w
            span = locate(r["sentence"], surface)
            if span is None:
                missing.append((src, lg, w, si, surface, r["sentence"]))
                continue
            a, b = widen(r["sentence"], *span, lg)
            rows.append({"source": src, "word": w, "lang": lg, "sent_idx": si,
                         "surface": nfc(r["sentence"])[a:b], "start": a, "end": b})
    for r in csv.DictReader(open(os.path.join(DATA, "anchor_sentences.csv"), encoding="utf-8")):
        assert None not in r, f"anchor_sentences.csv: unquoted comma in row {r}"
        span = locate(r["sentence"], r["anchor"])
        if span is None:
            missing.append(("anchor", "en", r["anchor"], "0", r["anchor"], r["sentence"]))
            continue
        a, b = widen(r["sentence"], *span, "en")
        rows.append({"source": "anchor", "word": r["anchor"], "lang": "en", "sent_idx": "0",
                     "surface": r["sentence"][a:b], "start": a, "end": b})

    if missing:
        for m in missing:
            print("UNLOCATED:", " | ".join(m))
        sys.exit(f"{len(missing)} targets could not be located; add them to SURFACE")
    out = os.path.join(DATA, "target_spans.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}: {len(rows)} spans, 0 unlocated")


if __name__ == "__main__":
    main()
