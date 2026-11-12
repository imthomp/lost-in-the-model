"""
2A: native-tag re-grounding intervention (free / untrained prompt).

Hypothesis: untranslatables lost their native grounding and drifted toward
English. Prepending a native language tag (the autonym, e.g. "Português:") to
each sentence re-injects language identity. Because controls already retain
their grounding (they have clean English equivalents), re-grounding should help
the *drifted* untranslatables MORE than the controls — a differential effect.

Metric scheme (see notes):
  english_distance  — cosine distance to the English anchor (was d_en)
  native_distance   — cosine distance to the native anchor (language centroid,
                      leave-one-out). Semantic-neighbor anchor comes next.
  english_bias      — native_distance - english_distance (signed; >0 favors English)
  bias_correction   — english_bias(untagged) - english_bias(tagged)
                      (>0 = the tag pulled the word back off the English pole)

This is the cheap probe: it reuses the feasibility data and needs no new words.
mBERT has no native language-token prior, so a null here is plausible — that
result motivates the trained-soft-token version (2B).

Run:
  source .venv/bin/activate
  python src/intervention.py
"""

import numpy as np
import torch
from collections import defaultdict
from transformers import AutoTokenizer, AutoModel

from feasibility import (
    ALL_WORDS, ANCHOR_SENTENCES, MODEL_NAME,
    cosine_distance, _embed_in_context, get_word_embedding,
)

# Native autonyms — the tag is the language's own name for itself, so we
# re-inject native identity rather than English tokens (which would confound).
AUTONYMS = {
    "pt": "Português", "da": "Dansk", "de": "Deutsch", "cy": "Cymraeg",
    "fi": "Suomi", "fr": "Français", "es": "Español",
}

FOCUS = 5  # layer index 5 == L6, the layer where flattening peaks


def tag_sentence(sentence: str, lang: str) -> str:
    """Prepend the native autonym, sentence-level (one tag up front)."""
    return f"{AUTONYMS[lang]}: {sentence}"


def word_embeddings(model, tokenizer, device, tagged: bool) -> dict:
    """word -> {lang, is_unt, anchor, emb (12,768)} under one condition."""
    out = {}
    for word, lang, sentences, anchor, is_unt in ALL_WORDS:
        sents = [tag_sentence(s, lang) for s in sentences] if tagged else sentences
        out[word] = {
            "lang": lang, "is_unt": is_unt, "anchor": anchor,
            "emb": get_word_embedding(model, tokenizer, sents, word, device),
        }
    return out


def native_centroids_leave_one_out(embs: dict) -> dict:
    """word -> native anchor = mean of *other* same-language words (12,768).

    Leave-one-out so a word is never compared to a centroid it helped define.
    """
    by_lang = defaultdict(list)
    for w, d in embs.items():
        by_lang[d["lang"]].append(w)
    out = {}
    for lang, words in by_lang.items():
        stack = np.stack([embs[w]["emb"] for w in words])  # (n, 12, 768)
        total = stack.sum(axis=0)
        for i, w in enumerate(words):
            out[w] = (total - stack[i]) / (len(words) - 1)
    return out


def measures(embs: dict, anchor_embs: dict) -> dict:
    """word -> {english_distance, native_distance, english_bias} per layer."""
    natives = native_centroids_leave_one_out(embs)
    out = {}
    for w, d in embs.items():
        we = d["emb"]
        anc = anchor_embs[d["anchor"]]
        ned = natives[w]
        e_dist = np.array([cosine_distance(we[l], anc[l]) for l in range(12)])
        n_dist = np.array([cosine_distance(we[l], ned[l]) for l in range(12)])
        out[w] = {
            "lang": d["lang"], "is_unt": d["is_unt"],
            "english_distance": e_dist,
            "native_distance": n_dist,
            "english_bias": n_dist - e_dist,
        }
    return out


def group_mean(measured: dict, key: str, is_unt: bool) -> np.ndarray:
    vals = [m[key] for m in measured.values() if m["is_unt"] == is_unt]
    return np.mean(vals, axis=0)


def main():
    device = torch.device("cpu")
    print(f"Device: {device}\nLoading {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval().to(device)
    print("Model loaded.\n")

    # English anchors stay UNTAGGED in both conditions: they are the fixed
    # English pole, so the reference point must not move.
    anchor_embs = {
        a: _embed_in_context(model, tokenizer, s, a, device)
        for a, s in ANCHOR_SENTENCES.items()
    }

    print("Extracting embeddings (untagged) ...")
    untagged = measures(word_embeddings(model, tokenizer, device, tagged=False), anchor_embs)
    print("Extracting embeddings (native-tagged) ...")
    tagged = measures(word_embeddings(model, tokenizer, device, tagged=True), anchor_embs)

    # ── Report at the focus layer ────────────────────────────────────────────
    print("\n" + "=" * 64)
    print(f"NATIVE-TAG INTERVENTION  —  layer L{FOCUS + 1}")
    print("=" * 64)
    print(f"{'group':16s} {'english_bias':>14s} {'+tag':>10s} {'bias_correction':>18s}")
    print("-" * 64)
    for label, is_unt in [("untranslatable", True), ("control", False)]:
        b0 = group_mean(untagged, "english_bias", is_unt)[FOCUS]
        b1 = group_mean(tagged, "english_bias", is_unt)[FOCUS]
        print(f"{label:16s} {b0:>14.4f} {b1:>10.4f} {b0 - b1:>18.4f}")

    du = group_mean(untagged, "english_bias", True)[FOCUS] - group_mean(tagged, "english_bias", True)[FOCUS]
    dc = group_mean(untagged, "english_bias", False)[FOCUS] - group_mean(tagged, "english_bias", False)[FOCUS]
    print("-" * 64)
    print(f"Differential (untranslatable - control) bias_correction: {du - dc:+.4f}")
    print("  > 0  => tag re-grounds the drifted untranslatables MORE  (hypothesis holds)")
    print("  ~ 0  => uniform shift, washes out in the gap  (crack 2)")
    print("  < 0  => tag helps controls more  (hypothesis fails)")

    # Mechanism breakdown: did english_distance fall and native_distance hold?
    print("\nMechanism (untranslatables, L{}):".format(FOCUS + 1))
    for key in ("english_distance", "native_distance"):
        v0 = group_mean(untagged, key, True)[FOCUS]
        v1 = group_mean(tagged, key, True)[FOCUS]
        print(f"  {key:18s} {v0:.4f} -> {v1:.4f}  (Δ {v1 - v0:+.4f})")

    # ── Per-language differential, for robustness ────────────────────────────
    print("\nPer-language differential bias_correction (L{}):".format(FOCUS + 1))
    langs = sorted(AUTONYMS)
    for lang in langs:
        def gm(measured, is_unt):
            vals = [m["english_bias"] for m in measured.values()
                    if m["is_unt"] == is_unt and m["lang"] == lang]
            return np.mean(vals, axis=0)[FOCUS] if vals else np.nan
        d = (gm(untagged, True) - gm(tagged, True)) - (gm(untagged, False) - gm(tagged, False))
        print(f"  {lang}: {d:+.4f}")

    np.savez(
        "results/intervention_native_tag.npz",
        **{f"untagged_{w}_bias": m["english_bias"] for w, m in untagged.items()},
        **{f"tagged_{w}_bias": m["english_bias"] for w, m in tagged.items()},
    )
    print("\nSaved per-word english_bias to results/intervention_native_tag.npz")
    print("Done.")


if __name__ == "__main__":
    main()
