"""
Locate a target word's subword tokens by character span (from data/target_spans.csv).

Replaces the old substring matcher, which kept a token only if the whole word was a
substring of that single token and otherwise silently averaged the entire sentence.
"""
import csv
import os
import unicodedata

SPANS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "target_spans.csv")


def nfc(x):
    return unicodedata.normalize("NFC", x)


def load_spans(path=SPANS_PATH):
    """{(source, word, lang, sent_idx): (start, end)} over NFC-normalized sentences."""
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        out[(r["source"], r["word"], r["lang"], str(r["sent_idx"]))] = (int(r["start"]), int(r["end"]))
    return out


def anchor_key(anchor):
    return ("anchor", anchor, "en", "0")


def encode_with_target(tokenizer, sentence, span, max_length=128):
    """Tokenize the NFC sentence and return (encoding, target_token_indices).

    Indices are the tokens whose character offsets overlap the span. Raises if none
    do (e.g. span truncated away) -- never falls back to other tokens.
    """
    s = nfc(sentence)
    enc = tokenizer(s, return_tensors="pt", truncation=True, max_length=max_length,
                    return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    a, b = span
    idx = [i for i, (x, y) in enumerate(offsets) if y > x and x < b and y > a]
    if not idx:
        raise ValueError(f"no tokens overlap span {span} ({s[a:b]!r}) in {s!r}")
    return enc, idx
