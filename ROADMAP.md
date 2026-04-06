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

## Week 10 (Mar 8–14): Dataset Construction + Baseline Embeddings

**Goal:** Finalize the full word list; extract embeddings on the cluster.

- [ ] Expand word list to ~80 untranslatables across 10+ languages
  - Operationalization criterion (Jeff Olmo): include only words with no single-word or short-phrase English equivalent, verified against Wiktionary/WordNet/Dictionary of Untranslatables
  - Languages to add beyond pilot 7: consider ru, ja (XLM-R only), tr, ko, or others depending on tokenization quality
  - Aim for 3–5 untranslatable/control pairs per language, same-domain controls
- [ ] **Add cultural-noun tier** (professor feedback): 5–8 culturally-specific concrete nouns with no English cousin (food names, material culture)
  - Examples: *injera* (et), *brigadeiro* (pt), *stroopwafel* (nl), *mole* (es), *lefse* (no), *poutine* (fr-CA)
  - Anchor: nearest English food-category word (bread, candy, pastry, sauce)
  - Tests whether flattening extends beyond abstract emotional vocabulary
- [ ] **Add English controls as boundary condition** (professor feedback): same English word as both input and anchor → d_en ≈ 0; establishes lower bound of compression scale alongside the random baseline upper bound
- [ ] Build data/words.csv and data/sentences.csv (structured data files)
- [ ] Write src/extract_embeddings.py
  - Extract all 12-layer embeddings for each word, save as .npy indexed by (model, word, layer, sentence_idx)
  - Run mBERT and XLM-R in same script; cache everything to disk
- [ ] Submit SLURM job; verify embeddings are sane (d_en in expected range, Δ pattern consistent with pilot)
- [ ] Verify full 4-condition gradient: English controls (≈0) → untranslatables → same-language controls → random baseline (≈0.69)

---

## Week 11 (Mar 15–21): RQ1 Full Analysis + Check-in

**Goal:** Layer-wise flattening analysis, attention head breakdown, probing classifiers.

- [ ] Layer-wise Δ_L for all languages (extend section_c logic from feasibility.py to full dataset)
- [ ] **Attention head analysis** (Myles Barney feedback)
  - Compute d_en per attention head in the final 4 layers
  - Check whether flattening is concentrated in specific heads (may reveal head-level cultural encoding)
  - Plot: x = head index, y = d_en or Δ, grouped by language
- [ ] Probing classifiers: can culture-of-origin be decoded from embeddings at each layer?
  - sklearn logistic regression with LOO-CV
  - Input: layer-l embedding; label: language (or cultural-region)
  - Note: per-language n will be small; frame as exploratory
- [ ] Mid-project check-in with instructor

---

## Week 12 (Mar 22–28): RQ2 Activation Patching

**Goal:** Build and run the patching pipeline.

- [ ] Implement activation patching via HuggingFace hooks
  - TransformerLens may not support mBERT; manual hooks are the fallback
  - For each untranslatable word in language L: patch activations from English anchor run into L run at each layer; measure change in d_en
- [ ] Compare patch effects:
  - Genealogically related vs. unrelated language pairs
  - High-Δ (strongly flattened) vs. low-Δ (preserved) words
- [ ] Generate heatmaps: x = layer, y = word or language, color = patch effect magnitude

---

## Week 13 (Mar 29–Apr 4): Causal Tracing + XLM-R + Optional Extensions

- [ ] Finalize causal tracing; compare mBERT vs. XLM-R flattening patterns
- [ ] **Optional: Qwen 2.5 as third model** (Jared Wilson feedback)
  - Decoder-based multilingual model; extract hidden states (not logits)
  - Tests whether encoder-specific flattening pattern generalizes to decoder architectures
  - Feasibility check: does Qwen 2.5 expose per-layer hidden states via HuggingFace?
- [ ] **Stretch: Sparse autoencoder analysis** (Jay Orten feedback)
  - If an open-source SAE for mBERT/XLM-R exists (check EleutherAI SAEBench), use it to identify interpretable features active for untranslatable words
  - Richer than cosine distance alone; identifies *which* English features are activating
- [ ] **Optional: Cross-lingual non-English anchors** (Coulson Rich feedback)
  - For words that may exist in two non-English languages (e.g., does a German word approximate saudade?), test whether d_en differs when routed through a non-English high-resource language
  - Relevant to RQ2

---

## Week 14 (Apr 5–21): Analysis, Write-up, Figures

- [ ] Full figures: per-language Δ by layer, attention head heatmaps, patching heatmaps
- [ ] Write final report
  - Explicitly address validity concern in methods (Koby Lewis / Nathan Browne feedback): the Δ design controls for legitimate semantic proximity; this must be stated clearly, not assumed
  - Operationalize "untranslatable" formally in dataset section (Jeff Olmo)
  - Note SAE and cross-lingual anchors as future work
  - Acknowledge scale concern (5/9 reviewers): justify 80-word scope, note pilot already validates smaller-scale conclusions
- [ ] Presentation prep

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
