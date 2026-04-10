# Roadmap: Lost in the Model

## Research Questions
- **RQ1 (Semantic Flattening):** Do untranslatable words cluster toward English anchors more than matched translatable controls? Measured by Δ_L = mean_d_en(untranslatables) − mean_d_en(controls) within each language. Δ < 0 = flattening.
- **RQ2 (Language Borrowing):** Do models route low-resource untranslatables through high-resource representations? Measured by activation patching.

---

## Completed (Week 9 and earlier)

- [x] Feasibility pilot (src/feasibility.py, v1–v3)
  - 7 languages × 3 untranslatable/control pairs each (pt, da, de, cy, fi, fr, es)
  - 3 sentences per word, embeddings averaged before computing d_en
  - Random baseline: 7 deliberately mismatched pairs, ceiling ~0.69 at L6
  - Flattening confirmed: Δ < 0 at L6 in all 7 languages
    (da: −0.131, de: −0.058, fi: −0.074, cy: −0.067, pt: −0.047, fr: −0.046, es: −0.071)
  - Effect consistent across layers 1–11; partial recovery at layer 12
- [x] Proposal submitted and presented (proposal.tex)
- [x] Peer feedback collected (feedback.csv) and analyzed

### Design decisions locked in
- Metric: d_en = cosine distance from word embedding to English anchor embedding
- Within-language delta Δ_L (not CSP ratio, not d_L — both dropped)
- Controls: same-language, same-semantic-domain translatable words with exact English translations
- Latin-script languages only for pilot (ru/ja dropped — mBERT CJK tokenization artifacts; revisit with XLM-R)

---

## Week 10 (Mar 8–14): Dataset Construction + Baseline Embeddings ✅

**Goal:** Finalize the full word list; extract embeddings on the cluster.

- [x] Expand word list to 50 untranslatables across 14 languages (pt, da, de, cy, fi, fr, es, nl, no, it, ru, ja, ko, tr)
  - Operationalization criterion (Jeff Olmo): include only words with no single-word or short-phrase English equivalent, verified against Wiktionary/WordNet/Dictionary of Untranslatables
- [x] **Add cultural-noun tier** (professor feedback): 8 culturally-specific concrete nouns (injera, brigadeiro, stroopwafel, mole, lefse, feijoada, baklava, kimchi)
- [x] **Add English controls as boundary condition** (professor feedback): 8 English words as both input and anchor → d_en ≈ 0
- [x] Build data/words.csv and data/sentences.csv
- [x] Write src/extract_embeddings.py; extract mBERT + XLM-R embeddings on cluster
- [x] Verify full 4-condition gradient confirmed (mBERT L1: en_ctrl=0.098 < unt=0.434 < ctrl=0.516 < random=0.699)

---

## Week 11 (Mar 15–21): RQ1 Full Analysis + Check-in ✅

**Goal:** Layer-wise flattening analysis, attention head breakdown, probing classifiers.

- [x] Layer-wise Δ_L for all languages (results/analysis_*.png)
- [ ] **Attention head analysis** (Myles Barney feedback) — deferred to future work (out of scope for paper)
- [x] Probing classifiers: both probes run (src/probing.py → results/probing_*.png)
  - Category probe: mBERT peak 0.93 at L9-10; XLM-R peak 0.98 at L18-19
  - Language-of-origin probe: inverted — untranslatables retain more language geometry
- [x] Mid-project check-in with instructor (Mar 19)

---

## Week 12 (Mar 22–28): RQ2 Activation Patching ✅

**Goal:** Build and run the patching pipeline.

- [x] Implement activation patching via HuggingFace hooks (src/patch.py)
  - Used manual register_forward_hook (TransformerLens doesn't support mBERT)
  - Fixed 3 bugs: subword token lookup fallback, 2D vs 3D tensor hook, XLM-R encoder path
- [x] mBERT job 11067484 — COMPLETED; results/patch_effects_bert-base-multilingual-cased.csv
- [x] XLM-R job 11067734 — COMPLETED; results/patch_effects_xlm-roberta-large.csv
- [x] Patch heatmaps generated: results/patch_*.png

---

## Week 13 (Mar 29–Apr 4): Analysis Wrap-Up ✅

- [x] Finalize causal tracing; compare mBERT vs. XLM-R (src/compare.py → results/compare_*.png)
- [ ] Qwen 2.5 as third model — **SKIPPED** (time constraint; noted as future work in paper)
- [ ] SAE analysis — **SKIPPED** (no open-source mBERT/XLM-R SAE confirmed; future work)
- [ ] Cross-lingual non-English anchors — **SKIPPED** (future work)

---

## Week 14 (Apr 5–21): Write-Up + Figures ✅

- [x] Full figures generated: analysis_*.png, probing_*.png, patch_*.png, compare_*.png
- [x] Paper draft written: paper_draft.tex (ACL format, full paper with all results)
  - Δ paradox argument explicit in Methods
  - Untranslatable operationalization in Dataset section
  - SAE + cross-lingual anchors + attention heads noted as future work
  - Scale justified in Dataset section
- [ ] Presentation prep (slides) — TODO before Apr 22

---

## Finals (Apr 22): Final Report Due

---

## Instructor Feedback (Week 10)

| Feedback | Action |
|---|---|
| Experiment with English vs. other-language controls | Added as boundary condition in Week 10; present full gradient in figures |
| How do you distinguish flattening vs. similar meanings? | Sharpened Δ paradox argument: controls are exact translations so should sit closer; if untranslatables are even closer, it's representational not semantic |
| Consider words with no close English cousin (e.g., food names) | Added cultural-noun tier (injera, brigadeiro, etc.) to Week 10 dataset |
| How will you measure "understanding"? | Clarified: we measure representational geometry, not understanding; downstream task performance is future work |

## Peer Feedback Summary (Week 9)

| Reviewer | Feedback | Action |
|---|---|---|
| Koby Lewis | High cosine similarity may reflect legitimate similarity, not flattening | Addressed by Δ design; **state this explicitly in paper** |
| Nathan Browne | Saudade has close English synonyms; cultural artifacts would differ | Same concern as Koby; Δ handles it |
| Jeff Olmo | Operationalize "untranslatability" more formally | Add inclusion criterion to dataset section |
| Myles Barney | Evaluate across attention heads, not just layers | Added to Week 11 |
| Jay Orten | Try sparse autoencoders; scale down to 20 words/3 langs | SAE as stretch; scale concern noted |
| Jared Wilson | Add Qwen 2.5 as a third model | Optional in Week 13 |
| Coulson Rich | Cross-lingual non-English anchors (does saudade exist in German?) | Optional in Week 13; future work |
| Angel Crawford | Account for similar meanings conveyed in phrases; timeline is ambitious | Phrase embeddings: future work |
| Vin Howe | Use models with prior exposure to the words | mBERT trained on Wikipedia so this is already true; not further actionable |
| Multiple (5/9) | Scale down, fewer languages/words | Pilot scale (21 pairs) already shows clean signal; full study at 80 words is justified |
