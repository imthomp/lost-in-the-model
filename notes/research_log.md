# Research Log: Lost in the Model

Log of work done each session. Updated at the end of each working session to make the final report easier to write.

---

## Pre-Week 9: Pilot Development

### Feasibility v1
- Built initial `src/feasibility.py`
- Used English words as controls — d_en collapsed to near zero for all controls, making the within-group comparison uninterpretable
- Lesson: controls must be non-English

### Feasibility v2
- Replaced controls with non-English concrete nouns matched to each source language (e.g., *porta*, pt, 'door')
- Avoided d_en collapse but introduced domain mismatch: concrete nouns are not in the same semantic neighborhood as untranslatables, so elevated control d_en reflected irrelevance rather than cultural distance
- Also tested ru/ja: mBERT CJK tokenization (char-by-char for Japanese) combined with weak anchors pushed d_en near/above random baseline ceiling — ru/ja dropped from pilot

### Feasibility v3 (current)
- Control redesign: same-language, same-semantic-domain translatable words with exact English translations (e.g., *saudade* paired with *tristeza*/'sadness')
- The comparison then becomes interpretable: does *saudade* sit closer to *longing* than *tristeza* does to *sadness*?
- Dropped CSP ratio (d_en / d_en + d_L) — language-level effects dominated d_L; simplified to pure d_en + within-language delta
- Dropped d_L entirely
- Added random baseline: 7 deliberately mismatched word→anchor pairs (e.g., *chuva*/rain → 'democracy'), sets d_en ceiling
- Also fixed anchor issue: Fernweh→wanderlust dropped because 'wanderlust' is just the English borrowing of Fernweh; replaced with Sehnsucht→yearning
- Final pilot word list: 7 languages (pt, da, de, cy, fi, fr, es) × 3 pairs each = 21 untranslatables + 21 controls

**Pilot results (mBERT, bert-base-multilingual-cased, CPU):**
- da: Δ = −0.131 at L6
- fi: Δ = −0.074 at L6
- de: Δ = −0.058 at L6
- cy: Δ = −0.067 at L6
- pt: Δ = −0.047 at L6
- es: Δ = −0.071 at L6
- fr: Δ = −0.046 at L6
- All 7 languages show Δ < 0 at L6 — flattening hypothesis confirmed at pilot scale
- Effect consistent across layers 1–11; partial recovery at layer 12
- Random baseline ceiling: ~0.69 at L6

---

## Week 9 (Mar 1–7): Proposal + Presentation

- Submitted `proposal.tex` (ACL format)
- Presented pilot results to class
- Received peer feedback from 9 reviewers (see `feedback.csv`)

### Key peer feedback (analyzed post-presentation)
- **Validity concern (Koby Lewis, Nathan Browne):** High cosine similarity could reflect legitimate semantic proximity, not flattening. The Δ design already handles this — controls have equally close English translations and still sit farther. Needs explicit statement in paper.
- **Operationalization (Jeff Olmo):** "Untranslatable" needs a formal inclusion criterion (no single-word EN equivalent, verified against Wiktionary/WordNet).
- **Attention heads (Myles Barney):** Evaluate per-head as well as per-layer — head-level specialization may be more informative.
- **Sparse autoencoders (Jay Orten):** SAEs could provide richer feature-level account than cosine distance. Stretch goal.
- **Third model (Jared Wilson):** Qwen 2.5 (decoder-based, multilingual) as optional third comparison.
- **Cross-lingual anchors (Coulson Rich):** Does *saudade* have a direct equivalent in German? Could route through non-English high-resource language. Future work.
- **Scale (5/9 reviewers):** Consider fewer words/languages. Pilot at 21 pairs already shows clean signal; 80-word full study is justified but scope discipline matters.

### Session: 2026-03-06 — Peer feedback analysis + project housekeeping

Analyzed all 9 peer reviews from feedback.csv. Categorized by impact:

- **Koby Lewis / Nathan Browne (validity):** The within-language Δ design already answers this — controls have equally close English translations and still sit farther. Needs explicit statement in paper.
- **Jeff Olmo (operationalization):** Added formal inclusion criterion: no single-word/phrase EN equivalent, verified against Wiktionary/WordNet.
- **Myles Barney (attention heads):** Added per-head d_en analysis to Week 11 plan.
- **Jay Orten (SAEs):** Noted as stretch goal / future work.
- **Jared Wilson (Qwen 2.5):** Added as optional Week 13 extension.
- **Coulson Rich (cross-lingual anchors):** Future work — does saudade have a German equivalent that the model routes through?
- **5/9 reviewers (scale down):** Pilot at 21 pairs already shows clean signal; 80-word scope is defensible.

Created:
- `ROADMAP.md` — replaces stale TODO.md; week-by-week plan with peer feedback incorporated
- `notes/research_log.md` — this file
- `proposal_updated.tex` — proposal.tex + five peer-feedback additions (original untouched)

---

## Week 10 (Mar 8–14): [TODO]

---

## Week 11 (Mar 15–21): [TODO]

---

## Week 12 (Mar 22–28): [TODO]

---

## Week 13 (Mar 29–Apr 4): [TODO]

---

## Week 14 (Apr 5–21): [TODO]

---

## Finals (Apr 22): Report Due
