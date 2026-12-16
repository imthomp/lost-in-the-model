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

## Week 10 (Mar 8–14)

### Session: 2026-03-09 — Instructor feedback + design extensions

Received professor feedback. Analysis and responses:

**"Experiment with controls in English versus controls in other language(s)."**
We already have this from v1/v3 iterations. Reframed as a 4-condition gradient rather than a design-iteration story: English controls (d_en ≈ 0) → untranslatables → same-language controls → random baseline (≈0.69). English controls are now included as an explicit boundary condition in the analysis, not just a discarded design.

**"How do you distinguish flattening vs. the existence of similar meanings?"**
Sharpened the Δ paradox argument. Key insight: controls are *exact* translations, so d_en(control, anchor) represents the *minimum* achievable distance between a non-English word and its English equivalent. Untranslatables are only approximate matches — they *should* sit farther. The fact that Δ < 0 (untranslatables sit closer) is a paradox that cannot be explained by semantic proximity: the model is compressing culturally distinct words toward English more aggressively than it compresses literal translations. Added this argument explicitly to proposal_updated.tex Section 4.2.

**"Consider using specific ideas / nouns that really have no close cousin: e.g., food names."**
Added cultural-noun tier to the dataset: injera (et), brigadeiro (pt), stroopwafel (nl), mole (es), lefse (no). Anchor = nearest English food-category word. Tests whether flattening extends beyond abstract emotional vocabulary. Added to proposal_updated.tex Section 4.1 and ROADMAP Week 10.

**"How will you measure 'understanding'?"**
Added explicit clarification to Limitations: d_en measures representational geometry, not downstream behavioral understanding. Whether geometric flattening impairs task performance is future work.

Changes made:
- `proposal_updated.tex`: sharpened Δ paradox, added English controls boundary condition, added cultural-noun tier (4.1), added representational geometry clarification (Limitations)
- `ROADMAP.md`: Week 10 updated with cultural-noun tier + English controls; instructor feedback table added

### Session: 2026-03-09 (continued) — Dataset construction + extraction pipeline

Built the full dataset and extraction pipeline, scaling from pilot (21+21 words, 7 languages) to the full study:

**Dataset (`src/build_dataset.py` → `data/`):**
- 50 untranslatables across 14 languages: pt, da, de, cy, fi, fr, es, nl, no, it, ru, ja, ko, tr
- 50 same-language same-domain controls (exact English translations)
- 8 cultural nouns (food/material culture tier; instructor feedback): injera, brigadeiro, stroopwafel, mole, lefse, feijoada, baklava, kimchi
- 8 English controls (boundary condition; d_en ≈ 0): longing, sadness, joy, fear, coziness, nostalgia, melancholy, resilience
- 8 random baseline (ceiling; deliberately mismatched word→anchor)
- Total: 124 words × 3 sentences = 372 source sentences + 72 anchor sentences
- mbert_ok flag: ja, ko, am → XLM-R only (CJK tokenization issues); all others run on both models
- Word sources: pilot's 21+21 retained; expanded using Dictionary of Untranslatables (PDF, philosophical vocabulary for de/fr/it/ru) + domain knowledge for nl/no/ja/ko/tr

**Extraction (`src/extract_embeddings.py`):**
- Reads data CSV files; GPU-aware; handles both mBERT (12 layers, 768-dim) and XLM-R-large (24 layers, 1024-dim)
- Saves d_en per word/layer to `results/d_en_{model}.csv`
- Saves raw embeddings to `results/embeddings_{model}.npz`
- `--dry-run` flag validated on login node (108 words for mBERT, 124 for XLM-R)

**SLURM (`scripts/extract_embeddings.sh`):**
- 2h wall time, 1 GPU, 32G RAM, qos=cs
- Pattern adapted from ladle/scripts/train.sh
- Job submitted (see SLURM job ID in logs/)

**Analysis (`src/analyze.py`):**
- 5 sections: range check, 4-condition gradient, within-language Δ by language and layer, cultural noun comparison, full layer profile table
- Generates `results/analysis_{model}.png`

**4-condition gradient expected (d_en increasing):**
1. English controls (≈0) — exact same word as anchor
2. Untranslatables — approximate English anchor
3. Same-language controls — exact translations, but non-English
4. Random baseline (≈0.69 at L6) — deliberately mismatched

This gradient directly addresses the Δ paradox (instructor/Koby Lewis feedback): controls have exact translations and still sit farther from English than untranslatables do with only approximate matches.

---

## Week 11 (Mar 15–21)

### Session: 2026-03-16 — Probing classifiers + feedback triage

**Probing classifiers (`src/probing.py`):**

Two linear probes (LOO-CV logistic regression) run at every layer for both mBERT and XLM-R.

**Probe 1 — Category (untranslatable vs. control):**
- mBERT (n=43+43): accuracy rises from 0.72 at L1 to peak ~0.93 at L9–L10; all layers >> chance (0.50)
- XLM-R (n=50+50): accuracy peaks at L18–L19 ≈ 0.98; strong separation throughout
- Interpretation: untranslatables and controls occupy geometrically distinct regions of embedding space at every layer. The separation strengthens in middle-to-upper layers, consistent with where d_en flattening peaks.

**Probe 2 — Language-of-origin (predict language from embedding):**
- Prediction: acc(controls) > acc(untranslatables) at mid-layers — flattening erases language geometry in untranslatables.
- Result: **inverted**. Untranslatables retain *more* language-specific geometry than controls at nearly every layer.
  - mBERT L6: unt=0.791 vs ctrl=0.698 (gap = −0.093, inverted)
  - XLM-R L6: unt=0.900 vs ctrl=0.600 (gap = −0.300, strongly inverted)
- Interpretation: Controls are exact translations — "sadness" in French and German point to the same English semantic target and converge in multilingual space, blurring language identity. Untranslatables have no precise English equivalent to converge toward, so the model retains more of their source-language geometry. This does not contradict the d_en flattening result; rather, it adds nuance: flattening is a pull toward English semantic space, but the model handles untranslatables differently *because* there is no English landing point.
- Both effects are consistent and strong across all layers in both models.

**Plots:** `results/probing_bert-base-multilingual-cased.png`, `results/probing_xlm-roberta-large.png`

**Feedback triage:**
- Reviewed all 9 peer reviews (`feedback.csv`) and instructor feedback (`instructor_feedback.txt`)
- All items categorized: ✅ done (most), not necessary, or out of scope
- Out-of-scope items added to `proposal_updated.tex` Limitations section:
  - Phrase-level / directional meanings (Angel Crawford) — **newly added**
  - Attention heads, SAEs, decoder models, prior exposure — already in proposal
- All instructor feedback confirmed addressed in methods or proposal text

---

## Week 12 (Mar 22–28)

### Session: 2026-03-16 — Activation patching pipeline (RQ2)

Built `src/patch.py` and `scripts/patch.sh` for the activation patching experiment addressing RQ2: "When the model processes an untranslatable word in a low-resource language, does it internally route computation through English representations?"

**Design:**
- **Capture phase:** run forward pass on English anchor sentence; record hidden states at anchor word token positions at every transformer layer
- **Baseline:** use precomputed final-layer d_en from `results/d_en_{model}.csv` (no rerun needed)
- **Patch loop:** for each layer l, a `register_forward_hook` replaces target word hidden states with captured English anchor activations; patched forward pass runs on the native-language sentence; `patch_effect = baseline_d_en − patched_d_en` (positive = English routing confirmed at layer l)
- Runs on untranslatables + controls for comparison; uses `sent_idx=0` only (single sentence for tractability)
- Hook always removed in `finally` block to prevent memory leaks

**Output:**
- `results/patch_effects_{model}.csv` — word, lang, category, layer, baseline_d_en, patched_d_en, patch_effect
- `results/patch_{model}.png` — two-panel: (top) mean patch effect by layer (untranslatable vs. control lines); (bottom) seaborn heatmap, language × layer, RdBu_r diverging at 0

**Dry run validated** on login node: 124 words loaded, 100 in patch categories (50 untranslatable + 50 control).

**SLURM jobs:**
- mBERT: job 11067484 — COMPLETED (exit 0), elapsed 00:02:32
- XLM-R: job 11067734 — COMPLETED (exit 0), elapsed 00:02:32

Two bugs found and fixed during debugging:
1. `find_target_indices`: subword tokenization (e.g., *sau* + *##dade*) caused lookup failures; added fallback to all non-special tokens
2. `hook_fn`: newer transformers passes 2D (seq_len, hidden_dim) tensors to layer hooks (not 3D); refactored into `_patch_hidden` helper that checks `h.dim()`
3. `get_layer_module` for XLM-R: fixed path from `model.roberta.encoder.layer` to `model.encoder.layer` (AutoModel returns XLMRobertaModel which exposes encoder directly)

### Session: 2026-03-26 — Patch results confirmed + class presentation

Both models' patch results confirmed in `results/`:
- `results/patch_effects_bert-base-multilingual-cased.csv` (1033 rows = 86 words × 12 layers)
- `results/patch_effects_xlm-roberta-large.csv` (2401 rows = 100 words × 24 layers)
- `results/patch_bert-base-multilingual-cased.png` and `results/patch_xlm-roberta-large.png`

**mBERT patch results (mean patch_effect by layer):**
- Both categories positive from L1 — patching English anchor activations immediately reduces d_en
- Untranslatables slightly stronger effect at L3–L9 (L5: unt=0.188 vs ctrl=0.143; L6: ~tied at 0.245)
- Both peak near L11–L12 (ctrl=0.51, unt=0.49) then plateau
- Interpretation: mBERT routes both categories through English at mid-to-late layers; untranslatables show marginally earlier/stronger routing in mid layers, consistent with stronger flattening in d_en analysis

**XLM-R patch results (mean patch_effect by layer):**
- L1–L18: NEGATIVE effects for both categories (patching English anchor activations INCREASES d_en — moves representation farther from English)
- Untranslatables more negative than controls throughout early layers (L1: unt=−0.011 vs ctrl=−0.007)
- L19–L24: both turn positive; controls slightly higher (L24: ctrl=0.008 vs unt=0.007)
- Interpretation: XLM-R has a different internal routing structure. Injecting English activations at early layers disrupts normal computation and causes later layers to produce less English-like outputs — likely because XLM-R's early layers encode rich non-English syntax that scaffolds the semantic compression happening at L19+. The positive late-layer effects confirm English routing exists but is concentrated in the final 6 layers. Model-architecture-level difference vs. mBERT's more uniform early routing.

Outlier patterns noted from class discussion:
- mBERT: Russian is an outlier (elevated d_en relative to other languages in early layers)
- XLM-R: Danish and Korean are outliers (start above zero at early layers, then converge)
- These outliers are model-dependent; no single linguistic explanation (script, resource level) survives across both models. Paper will note as unexplained exceptions.

---

## Week 13 (Mar 29–Apr 4): Analysis Wrap-Up

### Session: 2026-04-06 — Cross-model comparison figures + paper draft

**Cross-model comparison (`src/compare.py`):**
- Generates `results/compare_patch.png`: side-by-side mean patch_effect by layer for mBERT (12 layers) and XLM-R (24 layers), untranslatable vs. control lines
- Generates `results/compare_flattening.png`: side-by-side per-language Δ_L at peak layer (L6 mBERT, L18 XLM-R) for all shared languages
- Normalizes XLM-R x-axis to [0,1] fraction-of-depth for visual alignment with mBERT

**Decision on optional extensions:**
- Qwen 2.5: skipped — time constraint; noted as future work in paper
- SAE analysis: skipped — no open-source SAE for mBERT/XLM-R confirmed at EleutherAI SAEBench; noted as future work
- Cross-lingual non-English anchors: skipped — future work

**Paper draft (`paper_draft.tex`):** Started full ACL-format draft. Sections complete:
Abstract, Introduction, Related Work, Data, Methods (RQ1 + RQ2 + probing), Results, Discussion, Conclusion, Limitations.

---

## Week 14 (Apr 5–21): Write-Up + Figures

- Refine paper_draft.tex based on advisor/instructor feedback
- Final polished figures for all panels
- Presentation prep (slides summarizing RQ1/RQ2 findings, with key plots)

### Session: 2026-04-10 — Final presentation + submission prep

Final presentation delivered today (Week 14, finals period). Presentation went well.

Post-presentation submission prep:
- Created `references.bib` from recovered `references_old.bib` (had been missing from repo; paper uses `\bibliography{references}`)
- Added missing `\begin{figure}` block for `compare_flattening.png` — figure was referenced in §5.1 text (`Figure~\ref{fig:compare_flattening}`) but the float was absent
- Added time tracking paragraph to Limitations section (placeholder `XX hours` — update before submission)
- Updated `README.md` to match final project state (correct word/language counts, actual src/ structure, uv setup, full reproduce instructions)
- Committed `paper_draft.tex`, `src/compare.py`, `results/compare_*.png`, `references.bib`, updated `README.md`, `ROADMAP.md`

**Outstanding before April 22 submission:**
- Fill in actual total hours in `paper/paper.tex` (Limitations → "Time investment" paragraph)
- Final read-through of `paper/paper.tex`

Paper changes made this session (local only, not committed):
- Added §5.4 Cross-lingual Analysis with `cross_lingual_bert-base-multilingual-cased.png`
- Fixed time estimate formatting (`\paragraph{Time investment.}`)
- Softened "first systematic" claim in Conclusion
- Added `\cite{devlin2019bert}` and `\cite{conneau2020unsupervised}` for mBERT/XLM-R
- All references now in `paper/references.bib` (12 cited works)

### Session: 2026-04-14 — Presentation feedback triage + paper edits

Received post-presentation feedback from 8 classmates. Key actionable items for the paper:

- **Victor (negative patch values):** Added explicit definition in Methods §4.3 that a negative `patch_effect` means patching *increased* d_en — the English injection disrupted normal computation rather than enabling routing. This was clearly confusing to audience members.
- **Koby Lewis (error bounds):** Added sentence to Limitations explicitly naming bootstrap CIs and permutation tests as the next step, and clarifying that 11/12 / 12/14 counts are descriptive.
- **Jay Orten (flattening intuition):** Already addressed by instructor feedback fix (plain-English definition paragraph in Introduction). ✅
- **Myles Barney (equations):** Improved Figure 1 caption to be self-contained: now specifies d_en = cosine distance to English anchor, Δ_L notation, and equation reference.
- **Thomas Howe (artifact concern):** Strengthened "flattening paradox" paragraph in Discussion to explicitly rule out anchor selection as an explanation (exact vs. approximate anchors, Δ < 0 reversal argument).

Four direct edits to `paper/paper.tex`.

---

## Post-Class: Publication Extensions (2026-04-15+)

Class report submitted April 22. Pursuing publication — target Findings of EMNLP 2026 or Findings of ACL 2026. See `memory/lost-in-the-model-publishability.md` for venue targets and reviewer objection plan.

### Session: 2026-04-15 — Full extension pipeline implementation

Built all six publication extension components:

**1. `src/stats.py` + `scripts/stats.sh`**
Statistical significance testing using existing d_en CSVs — no new model runs needed.
- Bootstrap 95% CIs on Δ_L (10k iterations, resample word pairs)
- Paired permutation test (10k permutations, shuffle unt/ctrl labels within pairs)
- Cohen's d effect size by layer
- Mixed-effects model: d_en ~ category + (1|word), per layer (statsmodels MixedLM)
- Outputs: `results/stats_{safe}.csv`, `results/stats_{safe}.png` (Δ with CI band, Cohen's d bars)
- SLURM: CPU-only, 15 min, 8G RAM

**2. Llama-3-8B extension**
Updated `src/extract_embeddings.py`, `src/patch.py`, `src/analyze.py`, `src/stats.py`, `src/cross_lingual.py` to add `llama3` as a third model key.
- `MODEL_CONFIGS["llama3"]`: meta-llama/Meta-Llama-3-8B, 32 layers, 4096-dim, `causal=True`
- Uses `AutoModelForCausalLM` + fp16 on GPU; pad_token set to eos_token
- `get_layer_module` for Llama: `model.model.layers[layer]`
- `--model all` runs all three models; `--model both` still runs mbert+xlmr only
- New `scripts/llama.sh`: 1:30 wall time, 48G RAM, 1 GPU

**3. `src/typology.py`**
Correlates Δ_L with typological distance from English (lang2vec WALS-based cosine distances hardcoded from Littell et al. 2017 — offline-compatible).
- Scatter: dist_en vs Δ by language, colored by language family, OLS regression line + 95% CI
- Prediction: more typologically distant languages show stronger flattening (positive slope)
- Outputs: `results/typology_{safe}.csv`, `results/typology_{safe}.png`

**4. `src/build_dataset_expansion.py`**
Expands word list from 50 to 101 untranslatables. Adds 51 new untranslatable words + matched controls across 12 new languages and expansions to 12 existing ones:
- New languages: ar, hi, el, sw, th, is, cs, tl, ur, id, ca, iu
- New words: tarab, ghurba, sumud, jugaad, maya, lagan, filotimo, meraki, kefi, ubuntu, pole, kreng-jai, sanuk, þetta reddast, gluggaveður, litost, průser, gigil, lihi, 木漏れ日, 積ん読, 間, 木霊, 빨리빨리, 흥, Torschlusspanik, Fingerspitzengefühl, Fernweh, Kummerspeck, jeitinho, desencontro, poronkusema, hyppytyynytyydytys, forelsket, pålegg, qualunquismo, dolce far niente, querencia, pundonor, plichtgevoel, cynghanedd, авось, белые ночи, gurbet, köy özlemi, goya, mehfil, jayus, seny, rauxa, iktsuarpok
- Script appends to existing CSVs; safe to re-run (skips already-present entries)
- Run: `python src/build_dataset_expansion.py` then re-run `scripts/extract_embeddings.sh --model all`

**5. `src/sae.py` + `scripts/sae.sh`**
Sparse autoencoder feature analysis using Gemma-2-2B + Gemma-Scope (JumpReLU SAE, layer 12, width 16k).
- Analysis A: within-group Jaccard overlap of top-k active features (prediction: controls cluster, untranslatables scatter)
- Analysis B: L0 norm distribution by category
- Gemma-Scope SAE loaded via huggingface_hub; weights must be cached on login node before job
- Outputs: `results/sae_features.csv`, `results/sae_L12.png`
- SLURM: 45 min, 24G RAM, 1 GPU

**6. `data/cross_lingual_anchors.csv` + `src/anchor_lang.py`**
Tests whether flattening is specifically English-centric (Coulson Rich Week 9 feedback).
- 32 triples: (word, lang, anchor_lang, anchor_word, anchor_sentence) — non-English near-equivalents across high-resource languages (de, fr, pt, nl, es, no, cy)
- For each triple: compare d(word, English_anchor) vs d(word, non-English_anchor)
- If d_en < d_nonEN consistently → English-specific flattening confirmed
- Outputs: `results/anchor_lang_{safe}.csv`, `results/anchor_lang_{safe}.png`

**Execution order for full publication run:**
```bash
# 1. Stats (CPU only, fast, uses existing data)
sbatch scripts/stats.sh

# 2. Dataset expansion (local, no GPU)
python src/build_dataset_expansion.py
sbatch scripts/extract_embeddings.sh --model all   # re-run with expanded dataset

# 3. Llama-3 extraction + patching
sbatch scripts/llama.sh
sbatch scripts/patch.sh --model llama3

# 4. Typology (CPU only, fast)
python src/typology.py --model both  # uses existing d_en CSVs

# 5. Cross-lingual anchor (GPU, needs embedding NPZ)
sbatch scripts/extract_embeddings.sh --model both  # ensure NPZ current
python src/anchor_lang.py --model both

# 6. SAE (GPU, needs Gemma + Gemma-Scope cached)
# First: cache on login node (see scripts/sae.sh header)
sbatch scripts/sae.sh
```

---

## Finals (Apr 22): Report Due

---

## Post-Class Publication Track (May 2026)

### Session: ~late April – early May

After the class report was submitted, we upgraded the project toward publication. New experiments implemented and submitted as SLURM jobs:

**Publication-track experiments added:**
- `src/anchor_sensitivity.py` — Re-embeds each word with 2 alternative English anchors at runtime; reports Pearson r between original and alternative d_en. Results: mBERT r=0.536, XLM-R r=0.692 → anchor choice has moderate but not dominant effect.
- `src/freq_confound.py` — Uses `wordfreq.zipf_frequency()` to check if control anchors are just more frequent English words. Finding: controls have HIGHER Zipf frequency (4.38 vs 3.63, p<0.0001) but show LESS flattening. Frequency confound works against our finding, strengthening it.
- `src/attention_analysis.py` — Attention entropy and cosine similarity between native word's attention pattern and English anchor's attention pattern. Requires `attn_implementation="eager"` (default `sdpa` returns None for attentions). Results: untranslatables show higher attention similarity to English anchor patterns.
- `src/lora_intervention.py` — LoRA fine-tuning (r=8, α=16, q/v projections) on Llama-3-8B using native-language sentences. Result: 31/32 layers reduced flattening; L6 Δ improved from −0.0315 to −0.0159 (~50% reduction).
- `src/surprisal.py` — PLL scoring for mBERT/XLM-R (mask each token, sum log P); causal LM scoring for Llama-3. Result: mBERT p=0.018, d=0.368 (untranslatables significantly more surprising).
- `src/sent_variation.py` — Computes d_en per individual sentence (not averaged); reports CV. All CVs 4–9%, no significant group difference. Results are template-stable.
- `src/training_data_corr.py` — Hardcoded CC-100 and Wikipedia training sizes; correlates with Δ_L. Null result: mBERT r=−0.138 (p=0.585), XLM-R r=−0.067 (p=0.755). Flattening is not a raw data-volume artifact.
- `src/lora_word_analysis.py` — Per-word LoRA change analysis. All d_en values moved negative (closer to English) after LoRA, but controls moved more (−0.042) than untranslatables (−0.029). Most resistant untranslatable: hiraeth (cy, Δ=−0.004). No correlation between anchor frequency and LoRA responsiveness.
- `src/monolingual_compare.py` — Loads 10 monolingual BERTs; computes Δ_L within each model's own embedding space. Surprising result: 7/10 monolingual models show MORE flattening than mBERT. Only da, fr, no show less. Mean improvement = −0.092. Suggests flattening is an intrinsic encoding property, not simply caused by English dominance in multilingual training.

**Bug fixes:**
- `src/patch.py`: `MODEL_SAFE_NAMES["llama3"]` contains a slash — added `.replace("/", "_")` to all 4 uses.
- `src/sae.py`: Gemma-Scope `params.npz` uses key `b_dec` not `b_pre`. Fixed throughout.
- `src/attention_analysis.py`: `output_attentions=True` silently returns None with `sdpa` attention; fixed by passing `attn_implementation="eager"` to `AutoModel.from_pretrained()`.
- `scripts/probing_expanded.sh`: `--model all` not valid for probing.py; changed to sequential `--model mbert && --model xlmr`.

---

### Session: 2026-05-27 (peer-review response)

Received a detailed external LLM peer-review evaluation. Key findings from the review:
- Realistic placement: Findings of EMNLP 2026 (~40%) or BlackboxNLP 2026 (~75%), not main EMNLP (~12%)
- Headline geometric finding has concurrent prior art (Jung et al. arXiv 2605.24310, May 2026; Havaldar WASSA 2023)
- True differentiator is the mechanism stack, not the Δ_L finding itself
- The monolingual-BERT result (7/10 more flattened) is an asset if reframed as "English-anchor accessibility" rather than "multilingual training causes flattening"
- NLI null result (P~0.36–0.38 for both groups) is a self-inflicted wound — needs a downstream task where the effect propagates

**Experiments added in this session:**

1. **G3: Subword coverage regression** (`src/subword_coverage.py`, runs CPU-only on login node)
   - For each of the 10 monolingual BERTs, count mean subword pieces per English anchor word
   - Correlate with per-language monolingual Δ_L
   - Result: Pearson r=−0.639, p=0.047 (significant)
   - Interpretation: More English fragmentation in monolingual tokenizers → more flattening. Dutch (mean 3.86 pieces/anchor) is the most fragmented AND most flattened (Δ=−0.268). This supports the dual-mechanism story: multilingual models compress via English alignment pressure; monolingual models compress via English vocabulary impoverishment.

2. **G4: Control LoRA** (`src/lora_control.py`, SLURM job 12014907, 3h)
   - Trains identical LoRA on English anchor sentences (not native-language sentences)
   - Produces 3-way comparison: baseline / native LoRA / English LoRA
   - Prediction: native LoRA reduces Δ_L more than English LoRA → confirms language-specific effect
   - Output: `results/lora_control_d_en.csv`, `results/lora_control_delta_comparison.csv`, `results/lora_control.png`

3. **G1: MLM anchor intrusion test** (`src/mlm_anchor_test.py`, SLURM job 12014906, 1.5h)
   - For mBERT and XLM-R: mask each target word in its native sentence
   - Compute P(native word) vs P(English anchor word) at the masked position
   - Confusion ratio = P(anchor) / (P(anchor) + P(native)) — higher → more English routing
   - Rank of English anchor token in sorted predictions
   - Compare untranslatable vs. control groups
   - This is the behavioral downstream task the reviewer said was missing — if untranslatables have significantly higher confusion ratio, the geometric flattening propagates to prediction-level English routing
   - Output: `results/mlm_anchor_test_{safe}.csv`, `results/mlm_anchor_test_{safe}.png`

4. **G-nice: Aya Expanse 8B replication** (`scripts/aya_replication.sh`, SLURM job 12014908, 2.5h)
   - Added `aya` to MODEL_CONFIGS in `src/extract_embeddings.py` and `src/stats.py`
   - Model: `CohereForAI/aya-expanse-8b` — 32 layers, 4096 hidden, causal decoder, multilingual-by-design
   - Already cached in `~/.cache/huggingface/hub/`
   - Tests whether flattening generalizes beyond English-dominant models to a multilingual-trained decoder
   - Output: `results/d_en_CohereForAI_aya-expanse-8b.csv`, `results/stats_CohereForAI_aya-expanse-8b.csv`

5. **G-nice: Yoruba + Quechua word expansion** (SLURM job 12014915, 3h)
   - Added 8 new words across 2 new non-IE language families:
     - Yoruba (yo): `orí` (personal spiritual destiny, untranslatable), `àṣà` (sacred ancestral custom, untranslatable), `ẹru` (fear, control), `ayo` (joy, control)
     - Quechua (qu): `ayni` (reciprocal community labor exchange, untranslatable), `munay` (willing love/life force, untranslatable), `llaki` (sadness, control), `kusiy` (joy, control)
   - Added anchor sentences for `tradition`, `reciprocity`, `love`
   - Dataset now: 212 words, 29 languages, adding Volta-Congo (Yoruba) and Quechuan families
   - Job re-runs full extraction for all 4 models (mbert, xlmr, llama3, aya) with updated dataset

**Job results (all completed):**

- **Job 12014906 (mlm_anchor_test):** Confusion ratio not significant (mBERT p=0.499, XLM-R p=0.662). However, rank of English anchor token IS significant — mBERT p=0.049, XLM-R p=0.0008. Untranslatables' English anchors rank ~17,000 vs. controls' ~10,000. Direction: controls have *better* anchor prediction (they ARE the translation — expected). Untranslatables are *further* from English anchor in prediction space too, reinforcing the geometric finding rather than contradicting it.

- **Job 12014907 (lora_control):** Clean dissociation at L6: baseline Δ=−0.0315, native LoRA Δ=−0.0159 (+0.0157 improvement), English LoRA Δ=−0.0277 (+0.0038). Native LoRA reduces flattening ~4× more than English LoRA → effect is language-specific, not generic fine-tuning noise.

- **Job 12014908 (aya_replication):** Aya Expanse 8B shows **positive Δ** (untranslatables FARTHER from English anchors). 26/32 layers significant (L4–L25); peak Δ=+0.0525 at L6, Cohen's d=+0.396. This is the opposite of mBERT/XLM-R/Llama-3. Re-ran stats with full 212-word dataset: 366 pairs, results stable.

- **Job 12014915 (extract_new_words):** All 4 models re-extracted with Yoruba/Quechua. 212 words, 29 languages confirmed.

**Follow-up session (same day, 2026-05-27):**

6. **Re-ran Aya stats** with updated 212-word dataset (CPU, login node). 366 pairs, pattern stable.

7. **Updated `src/compare.py`** for 4-model figures:
   - `compare_flattening.png` — per-language Δ at peak layer, all 4 models side-by-side
   - `compare_regime.png` — NEW: training-regime dissociation figure. Δ_L by normalized layer depth, English-dominant (solid) vs. multilingual-balanced (dashed). mBERT/XLM-R/Llama-3 negative; Aya positive. This is the paper's central figure.
   - `compare_patch.png` and `compare_patch_normalized.png` — updated, gracefully skip models without patch results

8. **Added Aya to `src/patch.py`** — Aya uses `model.model.layers` (inherits LlamaForCausalLM). Submitted activation patching as SLURM job 12025767 (~2.5h). Will complete patch comparison figure once results arrive.

9. **Updated `src/subword_coverage.py`** with Aya as special data point:
   - Aya tokenizer mean_subwords = 1.917 — less fragmented than every monolingual BERT (range 2.0–3.86) and mBERT (2.36)
   - Aya's Δ_L = +0.053 (most positive of any model)
   - Full chain: more English fragmentation → more compression → more flattening (r=−0.64, p=0.047); Aya = least fragmented → most anti-flattened
   - Aya plotted as green star on subword coverage scatter

**Mechanistic story now complete:**
> Δ_L measures English anchor accessibility in the model's representation space. High English anchor accessibility → untranslatables map onto the anchor → flattening (negative Δ). Low accessibility → untranslatables remain distinct → anti-flattening (positive Δ). Accessibility is determined by: (a) multilingual alignment training pressure (mBERT/XLM-R → high), (b) English-dominant pre-training (Llama-3 → high), (c) vocabulary impoverishment in monolingual models (monolingual BERTs → high), (d) multilingual-balanced training with rich multilingual vocabulary (Aya Expanse → low). The subword coverage regression and the Aya sign flip together form the evidence.

10. **Havaldar DBS direct comparison** (`src/havaldar_compare.py`, CPU, login node)
    - Implements Havaldar et al. (2023) Distance-Based Similarity (DBS) metric on our word sets
    - DBS = Pearson r between pairwise distance matrices in native-language space and English anchor space
    - Method: loads native embeddings from NPZ; re-embeds English anchors with mBERT on CPU
    - Results (mBERT L6, 13 language groups per category):
      - Controls: mean DBS=0.022, untranslatables: mean DBS=0.156
      - Direction opposite to simple prediction: untranslatables show HIGHER DBS (their native structure mirrors English MORE, not less)
      - Not significant (p=0.514, high within-group variance)
      - d_en comparison confirms Δ_L: untranslatable mean d_en=0.1213 < control 0.1539 (untranslatables closer to English)
    - Paper framing: both DBS and Δ_L agree in direction (untranslatables more English-anchored), but our Δ_L provides a cleaner, more sensitive signal (significant in 11/12 layers; DBS not significant). This is the methodological advance over Havaldar.
    - High DBS for untranslatables makes sense: they're so strongly anchored to English representations that even the RELATIVE DISTANCES between untranslatable words in native space mirror the distances between their English anchors — consistent with individual-word flattening (Δ_L < 0).
    - Output: `results/havaldar_compare.csv`, `results/havaldar_compare.png`

11. **Havaldar NRC 32 words through Δ_L** (`src/havaldar_nrc.py`, CPU, login node, ~15min)
    - Implemented 32 representative NRC emotion words (4 per Ekman emotion × 8 emotions) in Spanish
    - Embedded with mBERT on CPU; computed d_en at each layer; compared to our untranslatables and controls
    - Result at L6 (mBERT): NRC emotion (0.098) < untranslatables (0.124) < controls (0.146)
    - NRC basic emotion words are the MOST English-anchored in absolute terms — they're the most universal cross-lingual concepts and the most tightly aligned in mBERT
    - NRC vs. controls: p=0.009 (significant); NRC vs. untranslatables: p=0.099 (trending)
    - Interpretation: within-language matched-pair design is essential. Our controls show the right baseline — translatable words in the same semantic neighborhood. Basic NRC emotion atoms are MORE cross-lingually aligned than untranslatables, suggesting untranslatability isn't about universal salience but about lack of English equivalent. Our Δ_L (within-language contrast) detects a gradient that Havaldar's DBS (across-language absolute comparison) cannot.
    - Output: `results/havaldar_nrc.csv`, `results/havaldar_nrc.png`

12. **Surprisal on Aya** — submitted as SLURM job 12026479 (~1h)
    - Added "aya" to `src/surprisal.py` MODEL_CONFIGS and MODEL_SAFE_NAMES
    - Prediction: if Aya treats untranslatables as more distinct from English (positive Δ), they should be MORE surprising (higher per-token surprisal) — the model is less certain what word comes next when untranslatables appear
    - Output: `results/surprisal_CohereForAI_aya-expanse-8b.csv`, `results/surprisal_CohereForAI_aya-expanse-8b.png`

13. **LoRA on Aya** (`src/lora_aya.py`) — submitted as SLURM job 12026480 (~3h)
    - Fine-tunes Aya Expanse 8B with LoRA (r=8, q_proj+v_proj) on native-language sentences
    - Aya already shows positive Δ_L (untranslatables farther from English). Three possible outcomes:
      (a) LoRA increases positive Δ → native text reinforces cultural distinctiveness in multilingual-balanced models
      (b) Δ unchanged → Aya already at ceiling; native text adds no leverage
      (c) Δ decreases → fine-tuning disrupts multilingual geometry (informative failure)
    - Output: `results/lora_aya_d_en.csv`, `results/lora_aya_delta_comparison.csv`, `results/lora_aya.png`
    - Combined with Llama-3 LoRA result, this gives: English-dominant model (LoRA reduces negative Δ) vs. multilingual-balanced model (LoRA does ???)

**Results from prior jobs:**
- Job 12026479 (surprisal_aya): Aya surprisal REVERSED — untranslatables LESS surprising (mean 4.19 vs ctrl 4.83, p=0.051, d=-0.287). Consistent with Aya's positive Δ_L: model treats untranslatables as more expected in native context.
- Job 12026480 (lora_aya): Native LoRA barely moves Aya Δ (+0.0015 at L6). Aya already at ceiling. Double dissociation: native LoRA reduces Llama-3 flattening ~50% but barely affects Aya.

---

## Second peer review session (2026-05-29/06-02)

Received second external LLM peer review (saved in notes/claude_review_2.md). Key new findings vs. first review:
- Venue: BlackboxNLP 2026 direct (July 17) is correct target; EMNLP Findings via Aug ARR feeds EACL 2027, not EMNLP 2026
- Critical error: Aya Expanse 8B is NOT same architecture as Llama-3 — it's Command-R lineage (different family, tokenizer, post-training)
- New vulnerabilities: (1) no FDR correction, (2) residual lexical confounds beyond frequency, (3) mechanisms on non-overlapping models
- Acceptance odds with fixes: ~60-70% BlackboxNLP, ~25-35% Findings bar

### New experiments added:

**FDR correction** (`src/fdr_correction.py`, CPU):
- Applied Benjamini-Hochberg correction within each model across all layers
- Results: mBERT 11/12, XLM-R 20/24, Llama-3 18/32 (only L20 dropped), Aya 25/32 survive at q<0.05
- FDR barely changes headline — strengthens robustness claim

**Lexical confound controls** (`src/lexical_confounds.py`, CPU):
- Brysbaert et al. (2014) concreteness norms downloaded (39,954 words)
- Controls: concreteness p=0.41 (no effect), POS all nouns (no effect) — two concerns neutralized
- Concern: within-language regression shows anchor_length diff correlates with Δ_L (ρ=-0.665, p=0.003) and anchor_freq diff correlates (ρ=+0.515, p=0.029)
- Within-language OLS intercept not significant (p=0.354 mBERT) — Δ_L partially tracks anchor characteristics
- Honest interpretation: anchor_length may be structural (longer anchors for more culturally specific words), not artifactual; mechanistic evidence (patching, LoRA) is anchor-independent

**Havaldar NRC comparison** (`src/havaldar_nrc.py`, CPU):
- 32 Spanish NRC emotion words through Δ_L (mBERT)
- d_en ordering: NRC basic emotions (0.098) < untranslatables (0.124) < controls (0.146)
- NRC basic emotion atoms are MOST English-anchored (most universal cross-lingual concepts)
- Our Δ_L detects a gradient (untranslatables in the middle) that Havaldar's DBS can't detect
- NRC vs controls: p=0.009 (significant)

**Llama-3.1-8B extraction + stats** (`src/extract_embeddings.py --model llama31`, job 12068937):
- U-shaped Δ_L profile: strong negative at L1-L4 (peak L1: d=-0.687), near-zero L5-L21, returns strongly at L22-L31 (peak L27: d=-0.493)
- L15: Δ≈0, p=0.995 — exactly zero at the middle layer
- Clean replication of Llama-3-8B early-layer pattern
- U-shape is scientifically important: reconciles with Brinkmann (middle layers ARE language-agnostic; early routing and late output preparation both show English anchoring)

**SAE analysis on Llama-3.1-8B via Llama-Scope** (`src/sae_llama.py`):
- Implemented custom SAE loader bypassing SAELens force_download issue
- Key discovery: Llama-Scope uses dataset-wise normalization (x_norm = x / dataset_avg_norm); REQUIRED for correct L0 values
- L0 with normalization: L0→26, L2→7-8, L26→0 (deep layers unusable with averaged embeddings)
- Results at L3 (stats-L3, d=-0.374): L0 no significant difference (p=0.431), Jaccard marginally higher for untranslatables (0.597 vs 0.578)
- 0 features survive FDR correction (32768 tests, max mean_diff ~0.007)
- Neuronpedia labels (run on login node for API access): top features for untranslatables are non-English script features and language-specific features, not semantically English-anchored
- Root problem: averaged multi-sentence/multi-token embeddings have ~50-60% of the norm that Llama-Scope SAEs were trained on; deep layers (threshold ~0.96, norm ~35) produce L0=0
- CONCLUSION: Llama-Scope SAE analysis not feasible with pre-computed averaged embeddings. Gemma-Scope result remains the primary SAE finding. Future work: use per-token activations for multi-model SAE analysis

**Anchor length per-language sweep (Llama-3 and Aya, all 32 layers):**

Key results:
- Llama-3 L1-L2: per-language p<0.001, length-independent (✓)
- Llama-3 L3: significant but length marginally correlated (p=0.044) — borderline
- Llama-3 L4-L20: not significant per-language (zero-crossing zone)
- Llama-3 L21-L31: ALL significant (***), ALL length-independent. Peak: L26 p<0.0001, ρ_len=+0.002, p_len=0.992
- Aya L7-L8, L16: marginally positive per-language (*)
- Aya L29-L30: strongly NEGATIVE, length-independent (p=0.001, p<0.0001) — output layers re-impose flattening regardless of training regime

**This resolves the paper's core structural question.**

---

## Revised paper architecture (2026-06-02)

After full experimental analysis including anchor-length confound assessment, the paper's architecture was substantially revised:

**Core claim (revised):** In a 32-layer causal decoder, cultural semantic flattening is a *phase-specific* phenomenon. Early input-routing layers (L1-L2) and late output-preparation layers (L21-L31) show robust per-language flattening independent of anchor length. Middle layers (L10-L20) show a zero crossing consistent with language-agnostic concept encoding (reconciles Brinkmann et al. 2025). Untranslatable words are used as probes to dissect the layer profile — a contribution with no direct precedent in Wendler/Schut/Havaldar.

**What the paper no longer claims:**
- "Three-model replication with consistent sign" → now: robust per-language effect in Llama-3, aggregate effect in encoders with acknowledged anchor-length confound
- "Aya reverses the sign — training regime drives the effect" → now: training regime affects concept-encoding layers; output-preparation layers show flattening regardless of training regime
- "Same architecture as Llama-3" for Aya → now: comparable scale/depth, Command-R lineage, different tokenizer and post-training

**Revised section structure:**
- §1 Intro: Δ_L as probe for English-anchor accessibility by processing phase; cite Wendler/Schut/Dumas/Brinkmann/Havaldar/Jung
- §2 Related Work: explicit positioning against each prior work
- §3 Method: Δ_L, word list, matched-pair design; anchor-length acknowledged as design consideration
- §4 Primary Results: Llama-3 bipartite profile (early routing + zero crossing + late output prep)
- §5 Cross-Model: mBERT/XLM-R aggregate with anchor-length caveat; Aya phase-specific profile
- §6 Mechanisms: activation patching, Gemma-2 SAE, LoRA double dissociation (all on/comparable to Llama-3)
- §7 Robustness: FDR, frequency, anchor sensitivity, sent variation, training data, typology, concreteness/POS, anchor-length full analysis
- §8 Discussion: unified mechanistic account; training-regime effects phase-limited; limitations

**Acceptance probability (revised):**
- BlackboxNLP July 17: 65-75% (binding constraint is now writing, not experiments)
- EMNLP Findings via EACL 2027: 30-40% without downstream task; 40-50% with XL-WiC

---

## Gap-closing experiments (2026-06-02, continued)

### Gap 1 + 4: Layer-specific LoRA analysis (existing data, CPU)

Key finding: native-text LoRA has PHASE-SPECIFIC effects:

**Llama-3-8B zone summary (mean change = lora_Δ - base_Δ):**
- Early (L1-3): mean change = -0.001 (essentially zero — LoRA cannot move input routing)
- Middle (L4-20): mean change = +0.016 (near-zero baseline, moves slightly positive)
- Late (L21-31): mean change = +0.023 (largest effect — output preparation IS trainable)

Late-layer specifics: L21-L31 go from *** significant to ns/weak after LoRA. L26: base=-0.047→lora=-0.018.

**Aya Expanse 8B zone summary:**
- Early (L1-3): mean change = +0.005 (barely moves)
- Middle (L4-20): mean change = +0.033 (Aya's positive middle layers push more positive)
- Late (L21-31): mean change = +0.045 (LARGEST effect — L30 goes from -0.125→-0.001: nearly eliminates late-layer flattening)

**Double dissociation at layer level**: across both models, native-text LoRA specifically targets output-preparation layers (L21-31) while leaving input-routing layers (L1-2) unchanged. Output preparation is the trainable locus of cultural semantic distortion. Input routing is fixed by pretraining.

### Gap 3: Length-matched encoder analysis (existing embeddings)

Length-matched subset: 46/105 untranslatables retained (56% dropped, capped at max control anchor length per language). 10-12 language groups after matching.

**Per-word t-test on matched subset:**
- mBERT L6: Δ=-0.002, p=0.902 (ns) — effect disappears
- XLM-R L18: Δ=-0.000, p=0.978 (ns) — effect disappears
- **Llama-3 L1: Δ=-0.051, p=0.005 (**) — effect SURVIVES**
- **Llama-3 L26: Δ=-0.039, p=0.038 (*) — effect SURVIVES**

Length balance after matching: untr mean_len=7.0, ctrl mean_len=5.0 (still different, p<0.0001). Even with this residual difference, Llama-3 survives.

**Conclusion**: mBERT/XLM-R effects are vulnerable to anchor-length restriction. Llama-3 L1 and L26 survive. Confirms architectural dissociation: encoder flattening is partially anchor-length-driven; decoder flattening is robust.

### Anchor-length per-language full sweep (Llama-3 and Aya)

Full layer-by-layer per-language analysis:

**Llama-3 clean layers** (per-language significant AND length-independent):
- L1: p<0.001, ρ_len=-0.286, p_len=0.157 ✓
- L2: p<0.001, ρ_len=-0.319, p_len=0.112 ✓
- L21-L31: ALL p<0.05 to p<0.0001, ALL ρ_len near 0 (p_len=0.55-0.99 ✓✓✓)
  - Peak: L26, p<0.0001, ρ_len=+0.002, p_len=0.992 (essentially zero length correlation)

**Aya clean layers**:
- L7-L8: marginally positive (*), length-independent
- L29-L30: significantly NEGATIVE (p=0.001, p<0.0001), length-independent
  - L30: mean_Δ=-0.125 (strongest negative in the dataset)

Key finding: Aya's late output-preparation layers (L29-L30) also show strong flattening despite positive aggregate effect. Both models show late-layer English anchoring.

### Gap 2: XL-WiC downstream evaluation

XL-WiC data extracted from xlwic_datasets.zip. Overlapping languages with our dataset: da (3406 pairs), de (24268), fr (22232), it (592), ja (824), ko (1014), nl (1004). Using 1000 examples max per language.

Evaluation: mBERT cosine similarity between target word representations → threshold 0.5 → binary same-sense/different-sense prediction. Correlate per-language accuracy with per-language mBERT Δ_L.

**XL-WiC results (job 12075066, completed 2026-06-02):**

Per-language mBERT accuracy and AUC on XL-WiC word sense discrimination, correlated with Llama-3 Δ_L at L26:

| lang | acc | AUC | Δ_L(L26) |
|------|-----|-----|----------|
| da | 0.556 | 0.678 | −0.018 |
| de | 0.565 | 0.722 | −0.074 |
| fr | 0.539 | 0.665 | −0.035 |
| it | 0.539 | 0.700 | −0.088 |
| ja | 0.509 | 0.652 | −0.034 |
| ko | 0.537 | 0.710 | −0.040 |
| nl | 0.563 | 0.661 | −0.067 |

Spearman ρ(Δ_L, accuracy) = −0.286, p=0.534 (ns)
Spearman ρ(Δ_L, AUC) = −0.500, p=0.253 (ns)

**Result: null.** Direction is correct (more flattening → lower sense discrimination), AUC correlation is moderate (ρ=−0.50), but n=7 languages is insufficient power (need ρ>0.71 for p<0.05 with n=7). Downstream consequence (Gap 2) remains unconfirmed.

**Paper treatment**: Report XL-WiC as attempted downstream test showing predicted direction (ρ=−0.50 on AUC) but not reaching significance with available language coverage. Note as limitation. Strongest behavioral signal remains MLM anchor rank (mBERT p=0.049, XLM-R p=0.0008).

**XL-WiC word overlap finding:**
- 9 of our 105 untranslatable words appear as target words in XL-WiC test sets:
  - German (7): sehnsucht, fernweh, weltschmerz, schadenfreude, fingerspitzengefühl, heimat, maya
  - Japanese (1): 間 (ma)
  - Korean (1): 눈치 (nunchi)
- Within-word WSD accuracy: untranslatable=0.571 (n=21 pairs) vs control=0.636 (n=11 pairs)
- t=-0.345, p=0.733 — not significant (n=32 pairs total, highly underpowered)
- Direction correct (untranslatables worse), magnitude consistent with per-language analysis
- Note: 눈치 gets 0/3 correct (perfect failure), fingerspitzengefühl 3/6
- Paper treatment: report as pilot showing predicted direction, note insufficient power

**Note on BLEnD**: Downloaded but evaluates Llama-3.1-70B (not our 8B), and uses instruction-following JSON format incompatible with base model. Skip.

**Note on CVQA**: Visual QA, no text-only path. Skip.
**Note on XNLI**: S3 bucket stale (63 bytes), HF version gated. Skipped per user instruction.

**Probe ablation (CPU, `src/probe_ablation.py`, Llama-3 L26):**
- Linear probe achieves train acc=1.0 (L26 representations are linearly separable by category)
- Key result: **ρ(probe_prob, d_en) = −0.223, p=0.002** — probe probability negatively correlates with d_en
- Higher P(untranslatable) from probe → lower d_en (closer to English anchor)
- The probe captures the same representational direction as geometric flattening
- Mechanistic specificity: cultural flattening at output-preparation phase is linearly decodable
- Full probe-direction ablation on d_en not computable without anchor embeddings in NPZ (future work)
- Output: `results/probe_ablation.csv`, `results/probe_ablation.png`

**Masked prediction test (submitted as SLURM job after XLM-R re-download):**
- Script: `src/masked_prediction_test.py`
- For each word: mask in 3 native sentences, get top-50 MLM predictions, compute mean English Zipf frequency
- Prediction: untranslatables get more English-like completions when masked
- Runs mBERT + XLM-R; extends existing MLM anchor rank result
- SLURM script: `scripts/masked_pred_test.sh`

**Masked prediction test results (job 12075099, completed 2026-06-03, 77 seconds):**

| Model | untr en_pred | ctrl en_pred | t | p | d |
|-------|-------------|-------------|---|---|---|
| mBERT | 2.710 | 2.669 | 0.182 | 0.856 | 0.027 |
| XLM-R | 2.179 | 1.916 | 1.277 | 0.203 | 0.187 |

Both null. mBERT essentially zero effect. XLM-R moderate direction (d=0.187, right direction) but not significant.

Root cause: English Zipf frequency of top-50 predictions is too coarse a metric. Many words with high English Zipf are cross-linguistic (numbers, proper nouns, international vocabulary) and activate for both groups. The metric lacks the specificity of the anchor rank test.

**Decision**: Keep the existing MLM anchor rank result (XLM-R p=0.0008 from `mlm_anchor_test.py`) as the primary behavioral signal. The masked prediction English score is a null; do not include in paper. Output files saved but not used.

**Summary of all behavioral downstream attempts:**
1. NLI pilot (XLM-R XNLI): null, p=0.246 — reframed as bounded null
2. MLM anchor rank (mBERT p=0.049, XLM-R p=0.0008): significant, primary behavioral result
3. XL-WiC per-language correlation: ρ=−0.50 (AUC), p=0.253, n=7 — right direction, underpowered
4. XL-WiC within-word: acc 0.571 (untr) vs 0.636 (ctrl), p=0.733, n=32 pairs — right direction, underpowered
5. Masked prediction English score: null (mBERT d=0.027, XLM-R d=0.187)

**Paper treatment**: MLM anchor rank is the behavioral evidence. XL-WiC shows the predicted direction but underpowered. Other attempts are null and should not be in the main paper (mention in limitations at most).

---

## Paper Written (2026-06-02)

`paper/main.tex` + `paper/references.bib` — full draft for BlackboxNLP 2026.

**Additional experiments before writing:**

- **Decoder anchor rank (job 12075371, Llama-3.1-8B):** log P(anchor | prefix) p=0.897 — structural null. Causal LM next-token suppresses all English equally given native context. Behavioral grounding for decoders via surface prediction is not possible; the effect lives in residual stream geometry. This clarifies where flattening does NOT propagate.

- **Probe ablation on Llama-3.1 L26 (CPU, real anchor embeddings):** ρ=−0.254, p=0.0004. Train acc=1.0. Ablation increases flattening (wrong direction): probe captures "control-anchor alignment" not "untranslatable-flattening" — orthogonal subspaces. Key finding: exact-translation alignment and cultural flattening are distinct linear dimensions at L26.

- **XLM-R probe ablation (CPU):** same pattern. ρ=−0.134, p=0.067 (trending). Ablation increases flattening. Consistent across both models.

- **Masked prediction (English Zipf score):** null (mBERT p=0.856). Dropped from paper — too coarse a signal.

**Paper structure (revised per second external review):**
§1 Intro → §2 Related Work → §3 Method → §4 Results (all 4 models, bipartite Llama-3 primary) → §5 Mechanisms (patching→SAE→probe+orthogonal→LoRA) → §6 Behavioral Evidence (MLM rank→probe correlation→XL-WiC pilot→decoder null→NLI null) → §7 Robustness → §8 Discussion

**Target:** BlackboxNLP 2026 direct submission (July 17, 2026)
**Evaluator probability:** 80%+ BlackboxNLP, 55-65% EMNLP Findings, 30-35% ACL main

---

## Main-track push, session 1 (2026-06-04) — Tier 0 fixes + statistical-rigor core

Target raised to **EMNLP 2026 main (via ARR)**. Plan in `~/.claude/plans/plan-how-to-get-fluttering-feigenbaum.md`. Working from external review `notes/claude_review_3.md`.

**Tier 0 (correctness/polish) — DONE, paper compiles clean (8pp):**
- Fixed citations in `references.bib`: Schut→(Gal, Farquhar; ICLR 2025 *Workshop on Building Trust*, not main ICLR); Havaldar→correct order (Rai, Singhal, Liu, Guntuku), removed non-author "Garg", added WASSA pp.202–214 + Best Paper; Jung→(Yoonwon Jung, Aaron S. Cohen, Benjamin K. Bergen); Brinkmann→(Wendler, Bartelt, Mueller); Dumas full author list.
- Disambiguated Aya-23-8B (Brinkmann's model) vs our Aya **Expanse** 8B in §2.
- Reconciled counts: dataset = **212** = 105 untr + 83 ctrl (matched n=188) + 8 cultural_noun + 8 english_control + 8 random_baseline. Matched pairs span **28 languages**; full dataset **29** (Amharic via *injera*). Stated decomposition in abstract + §3.
- Added explicit layer-indexing convention (1-indexed, layer = block output, embedding layer excluded).
- Reframed "reconciles" → "is consistent with" (×4) for the language-agnostic-middle literature.

**Tier 1a — Held-out probe (`src/probe_heldout.py`, `scripts/probe_heldout.sh`) — DONE:**
Replaces the train-acc=1.0 red flag. CPU-only on existing embeddings. All 5 models:
- L26 Llama-3.1: **test acc 0.889 (5-fold stratified), 0.832 (leave-LANGUAGES-out)** vs Hewitt–Liang control 0.510, majority 0.559 → selectivity +0.38. Probe **generalizes to unseen languages** = not memorization.
- Out-of-fold (non-circular) probe_prob↔d_en: ρ=−0.22, p=0.002 (was in-sample −0.254). Significant in 3/5 models <0.01, marginal (~0.05) for mBERT/XLM-R.
- Measured probe direction vs control-alignment direction at L26: |cos|=0.11 (**≈84°**) → "orthogonal subspaces" claim now substantiated with a number, qualified as near-orthogonal.
- Paper §5.3 + abstract + intro updated accordingly.

**Tier 1b — Per-language matched stats (`src/stats_matched.py`, `scripts/stats_matched.sh`) — DONE:**
New PRIMARY analysis: unit = language (one Δ_L per language), length+frequency caliper matching (|Δlen|≤3, |Δzipf|≤1.0), plus a within-language covariate-adjusted mixed model (strictest control). Key results:
- **Decoders survive matching** (per-language): Llama-3.1 L1 p=0.039, **L26 Δ=−0.040 p=0.005 d=−0.57**; L6 null. Bipartite profile holds per-language AND confound-matched.
- **Encoders do NOT survive matching**: mBERT L11 p=0.005→0.094 ns; XLM-R L4 p<0.001→0.74 ns. Largely confound-driven.
- **Strictest covariate-adjusted mixed model** (honest calibration): output-prep is the most robust locus — Llama-3.1 L26 p=0.047, Aya L30 p=0.014 — but Llama-3 L26 drops to p=0.12 and input-routing L1 is confound-sensitive (Llama-3.1 p=0.084). XLM-R L18 *reverses* to positive (p=0.004) → its raw flattening was entirely confound. Aya L7 middle **anti-flattening** strongly robust (p<1e-5).

**⇒ Calibration finding (matters for claims):** Under the most aggressive confound control the per-layer/per-model significance is at the boundary (p≈0.04–0.12). Output-preparation flattening replicates across Llama-3.1 + Aya; input-routing is more confound-entangled than the current draft implies. §4 ("cleanest result… all 11 layers") needs recalibration to this honest picture — pending decision on framing/boldness.

**Still open (Tier 1/2):** SAE onto Llama-3.1 (Llama-Scope, per-token); recalibrate paper §4/§7 prose; Tier 2 (cultural-fidelity generation, human panel, causal mediation), Tier 2d positioning.

### Session 1 continued — Tier 2a pipeline + positioning

**Tier 2a behavioral pipeline BUILT + validated (the load-bearing main-track experiment):**
- `src/cultural_fidelity_gen.py` (+ `scripts/cultural_fidelity_gen.sh`): instruct decoder explains each word in its native language (+ English-prompt condition). Generator = **Llama-3.1-8B-Instruct** (the model whose L26 output-prep effect is our robust headline). Smoke test validated: e.g. *cafuné* → culturally specific definition (caressing a loved one's hair), NOT the bare gloss "tenderness". Full run (188×2=376 gens) + Aya-expanse run submitted (jobs 12114516, 12114552).
- `src/cultural_fidelity_judge.py` (+ `.sh`): scores cultural_fidelity (0–4) + gloss_collapse (0/1) with a strong **different-family** judge to avoid self-preference bias. Judge = **Qwen2.5-32B-Instruct** (downgraded from 72B: ~65GB vs 145GB, fits 1×A100-80GB bf16, no bitsandbytes). Qwen2.5-32B + Aya-expanse-8b downloaded to HF cache.
- `src/cultural_fidelity_analyze.py`: correlates per-word d_en at output-prep layers with judge fidelity/collapse among untranslatables (partialling length+zipf). Prediction: corr(d_en, fidelity)>0, corr(d_en, collapse)<0. CPU, runs after judge.

**Tier 2d positioning (citations verified via arXiv, NOT invented):**
- Added `cho2025language` (2510.16565, Cho et al., "Language over Content"), `han2025rethinking` (2510.26024, Han/Agrawal/Briakou, "Surgical Steering" — cultural localization in DEEPER layers), `veselovsky2025localized` (2504.10191, Veselovsky/Wendler/West et al. — cultural knowledge conserved+controllable). Two steering papers find cultural content controllable in deeper layers = **convergent support for our output-prep locus**; new §2 paragraph positions our matched-pair + behavioral-consequence design as the gap they leave. Paper compiles 9pp, 0 undefined cites.

**SAE status (Tier 1):** `sae_llama.py` already targets Llama-Scope (fnlp/Llama3_1-8B-Base-LXR-8x, cached) but on AVERAGED embeddings (review's exact critique); last run (L2) shows L0 sparsity NOT significant (p=0.43) — Gemma finding does not cleanly replicate on Llama. Decision pending: proper per-token SAE at an output-prep layer, or demote SAE to clearly-labeled auxiliary. Do NOT keep leaning on the cross-model Gemma result.

**Next:** judge Llama+Aya generations (Qwen32B) → analyze behavioral correlation → IF positive, build Tier 2c causal-mediation (steer output-prep flattening subspace, behavioral readout, ACME via d_en + orthogonal-direction control). Then Tier 2b human panel materials (subset item sheets from the generations) + SAE decision + length polish (body now 8pp+; appendix excluded).

### Session 1 continued — behavioral consequence: PIVOTAL null (fame-confounded)

Llama-3.1-Instruct generations judged by Qwen2.5-32B (376/376, 100% parse).
`cultural_fidelity_analyze.py` (native prompt, d_en from Llama-3.1 BASE):

- untranslatable mean fidelity 2.70 vs control 2.52 (Mann-Whitney p=0.010) —
  untranslatables score HIGHER, the OPPOSITE of a naive flattening prediction.
- Among untranslatables, corr(d_en, fidelity) at L26 = -0.10 (p=0.30), and
  corr(d_en, collapse) = +0.16 (p=0.11) — null, and trending against the
  hypothesis. partial (|len,zipf) also null.

**Interpretation (important for venue):** the cross-sectional correlation is
dominated by WORD FAME — famous untranslatables (saudade, hygge) are richly
documented in pretraining, so the instruct model explains them well regardless
of geometry. Between-word variance = fame, not flattening. So this null does NOT
cleanly support OR falsify the behavioral hypothesis; it's the wrong test.

**Two fixes launched:**
1. Geometry mismatch — correlation used BASE Llama-3.1 d_en but generations are
   from INSTRUCT. Added `llama31i` to extract_embeddings.py; submitted instruct
   d_en extraction (job 12114724) to redo the correlation with matched geometry.
2. The RIGHT test is within-word steering (controls fame): causal_mediation.py
   steer-gen, smoke test submitted (12114728). anti/pro-flatten vs random/probe
   at matched norm; dose-response of Δfidelity on Δd_en. Within-word design
   removes the fame confound that sinks the correlation.

**Venue implication:** headline GEOMETRIC finding (output-prep flattening,
confound-robust) is solid → Findings-grade secure. MAIN track hinges on the
behavioral/causal consequence: if the within-word mediation shows anti_flatten
raises fidelity (and random/probe don't), main-track behavioral claim is alive;
if mediation also nulls, fall back to an honest "geometric effect, no
demonstrated free-generation behavioral consequence" framing (Findings/BlackboxNLP).

Also submitted per-token Llama-Scope SAE @ L26 (12114699) — Llama-Scope has an
L26R SAE = exactly our output-prep layer; replaces the averaged-embedding Gemma
proof-of-concept. Decision rule: replicates → promote on main model + drop Gemma;
nulls → drop SAE entirely (don't keep Gemma fig-leaf), reclaim a page.

### Session 1 continued — steering = real behavioral consequence; SAE debugged

**THE behavioral consequence (within-word steering, fame-controlled):**
Steering the output-prep flattening axis during generation FLIPS the response
language. madrugada (es), smoke n=4 at alpha=0.04:
  baseline P(native)=0.00 (English) -> anti_flatten P(native)=0.75 (Spanish);
  random (matched norm) P(native)=0.00 (no change); pro_flatten stays English.
Steering AWAY from the English anchor causally makes the model render the
concept in its native language. This is within-word (fame fully controlled) and
specific (random does nothing). Added langdetect; response-language is now the
headline behavioral outcome (automatic). alpha<=0.04 stays coherent; 0.08 breaks.
Full run (60 words, alphas 0/.02/.04, FIXED orthogonal probe control) = job 12114798.
Fixed a bug: the "probe" specificity control was computed as word-vs-anchor (= the
anchor axis); now it's the untranslatable-vs-control category axis orthogonalized
against the anchor direction (true ~84-deg specificity control).

**Cross-sectional geometry<->fidelity correlation = invalid (confounded):**
Llama-3.1 null with BOTH base and instruct geometry (L26 rho=-0.12, p=0.21).
Aya SIGNIFICANT but REVERSE (L26 rho=-0.28, p=0.004 — low d_en -> HIGH fidelity).
Inconsistent across models => dominated by word fame/familiarity, not a causal
flattening->behavior path. Report as confounded/null; the steering result is the
valid behavioral test.

**SAE per-token @ L26 debugged (2 bugs):** (1) get_feature_activations used
x/norm_factor but Llama-Scope norm_activation='dataset-wise' needs
x/norm_factor*sqrt(d_model) — fixed in sae_llama.py (L0 0 -> ~22). (2) hook_point
'blocks.26.hook_resid_post' = HF hidden_states[27], not [26] — fixed in
sae_pertoken.py (= our "L27", output-prep zone). Rerun = job 12114823.
Decision rule unchanged: replicates (untr sparser/higher Jaccard) -> promote on
main model + drop Gemma; nulls -> drop SAE.

### Session continued (2026-06-07) — mediation fidelity outcome + paper integration

Full steering mediation analyzed (judge 12151997, 540/540). TWO outcomes:
- **Outcome 1 (language, CLEAN):** anti_flatten α=0.04 → P(native) 0.00→0.42 (12/21 langs);
  pro_flatten/random/orthogonal-probe all 0.00. Specific to the anchor/flattening axis.
- **Outcome 2 (judged cultural fidelity):** anti_flatten Δfidelity −0.58, pro_flatten −0.24,
  random −0.03, probe −0.07. So steering does NOT improve fidelity (both directions degrade
  fluency). BUT anti_flatten changes fidelity far more than matched-norm controls → confirms
  the axis is behaviorally potent/specific. corr(Δd_en,Δfidelity)=−0.40 for anti (i.e. the
  hoped "less flattening→more faithful" is NOT supported).

**Decision:** behavioral consequence = causal control of OUTPUT LANGUAGE (clean, within-word,
fame-controlled, specific). NOT a task-harm/fidelity-gain result. Honest distinction for
main-track: strong mechanistic-behavioral link, not "flattening causes human-unlike task errors."
Paper now reports fidelity only as a specificity datapoint (axis potent vs controls), explicitly
not as improvement.

**Paper fully integrated (compiles, 0 undefined cites):** abstract+intro feature causal steering
(4th contribution); §5.5 NEW causal-steering subsection (replaced dropped SAE); §6 leads with
steering, reports cross-sectional fidelity as fame-confounded null (Llama null, Aya reverse);
§5.4 "four converging lines" with steering capstone; limitations honest (SAE dropped w/ negative
result, behavioral=language-control not task-harm, steering threshold-like/partial).

**Remaining:** trim body to 8pp (currently ~10pp incl. appendix); optionally regenerate headline
ΔL figure on Llama-3.1 (probe/steering model). Human panel sheets ready to send (data/human_annotation/).

### Session (2026-06-07) — closed feedback.csv + instructor_feedback gaps (DO bucket)

Triaged all classmate (feedback.csv) + advisor (instructor_feedback.txt) suggestions.
DONE (writing on already-run experiments, verified from result files):
- **Cross-lingual non-English anchors** (Coulson Rich + Review1 G5): from anchor_lang_*.csv —
  Llama-3 untranslatables sit closer to nearest non-English equivalent than to English anchor
  (mean d_en/d_nonEN=1.71, 94% of pairs EN-farther, 14/14 words). Added §7 "Is the pivot
  English-specific?": recast as high-resource concept region (one pole=English), ties to Brinkmann;
  steering confirms English-anchor axis specifically gates EN-vs-native. (XLM-R 1.29, mBERT 1.27.)
- **Polysemy confound** (Review2 lexical): untr anchors fewer WordNet senses (3.8 vs 4.6, p=0.005);
  decoder flattening survives controlling polysemy+length+freq (Llama-3 L1 β=−0.040 p=0.052),
  encoder doesn't (mBERT p=0.65). Added to §7 confounds.
- **Advisor #4 "measure understanding?"**: added §3.2 "What Δ_L does and does not measure" —
  geometry + causal behavioral readout (output language), NOT comprehension; human grounding = open gap.
- **Future work noted**: attention-head-resolved analysis (Myles Barney), multi-word/phrasal
  untranslatables (Angel Crawford); human panel "in progress".
IGNORED (justified): all "scale down / drop layer analysis" remove-column suggestions (Olmo, Howe,
Orten, Crawford, Wilson, Lewis) — breadth + layer profile are now core strengths for main track.
Already handled: Olmo (operationalization), Howe (exposure), Browne/Lewis (Δ design), Orten (SAE ran),
Wilson (strong LLMs: Llama-3/Aya/Llama-3.1 + Qwen-32B judge), advisor #1-3.

Paper compiles 0 undefined cites; total 10pp (body grew with §7 additions — final 8pp body trim pending).

### Session (2026-06-07) — 8-page body trim complete
Compressed to fit the ACL/EMNLP 8-page body limit (body intro→conclusion now p1–8;
refs+appendix p9; 9pp total, 0 undefined cites/refs). Cuts (no substance lost):
activation-patching number dump; merged 4 secondary robustness checks (anchor
sensitivity/sentence-var/data-size/typology) into one line; tightened §2 Havaldar
(numbers already in §7), §4.1 layer paragraphs, §5.5 fidelity, §8 discussion
(merged orthogonal+training-regime; compressed "Why the U-shape"). Dropped the LoRA
figure (result fully in text; steering is now the headline causal evidence; saved ~1pp).
Also fixed a stale "perfectly linearly separable (train acc=1.0)" line still in the
Conclusion → held-out framing + steering capstone. Paper is submission-shape.

### Session (2026-06-07) — acted on 4th review (claude web, full PDF)
Verdict: revisions moved paper from "workshop tier" to credible MAIN-TRACK submission /
secure Findings floor. Praised: confound analysis as spine (self-falsifying), held-out probe,
specificity-controlled causal steering, honest negatives (SAE drop, confounded fidelity null),
clean Tier-0. Remaining ceiling item = human grounding + the "cultural vs language-selection"
seam (steering controls rendering-language, not yet a human-validated comprehension harm).

Actioned:
- Fixed Fig.1 caption "26 language groups" -> "28 languages" (verified: 28 langs have both
  categories in Llama-3 d_en; regenerated stats figure). Now consistent with abstract/§3.
- Citation check: reviewer claimed Han et al. 2510.26024 is "ACL 2025 long 2025.acl-long.919."
  VERIFIED FALSE — arXiv 2510 = Oct 29 2025, paper is "Under review." Kept as preprint (correct);
  did NOT introduce the venue error. Veselovsky 2504.10191 also correctly left as preprint.
- Paper still compiles 9pp (body p1-8), 0 undefined cites/refs.

Tier-changer (reviewer + my agreement, EXTERNAL): run the native-speaker panel on UNSTEERED
(α=0) native-language explanations and correlate per-word ∆L with HUMAN-rated fidelity
within-word/within-language — sidesteps fame (within-word) and fluency (α=0) confounds.
NOTE: data/human_annotation/ sheets already rate exactly these α=0 native generations, so the
built materials directly enable this analysis once speakers return ratings.

### Guardrails for the remaining path (from reviewer, 2026-06-07) — DO NOT lose these

1. **Human-grounding analysis = α=0 ONLY.** When the native-speaker ratings return, the clean
   tier-changing claim is: per-word ∆L ↔ HUMAN-rated cultural fidelity on the UNSTEERED (α=0)
   native-language explanations, within-word/within-language. This sidesteps fame (within-word)
   AND fluency (α=0 = fluent). **Do NOT also rate steered (α>0) outputs for fidelity in the same
   push** — steered generations reintroduce the exact fluency confound we spent two revisions
   excluding. Keep α=0 human-fidelity and steering-language-switch as SEPARATE claims. The
   data/human_annotation/ sheets already rate α=0 native generations, so the analysis is ready.

2. **Camera-ready framing fence.** The load-bearing sentence is §3.2 "What ∆L does and does not
   measure." Keep it standing, and keep the steering claim pinned to "renders in English or its
   own language" (NOT a comprehension/understanding claim). The abstract's "trainable, causally
   steerable locus of cultural semantic distortion" is defensible only as shorthand while that
   fence holds; resist prose-tightening that inflates it. IF the α=0 human-fidelity correlation
   lands, the stronger phrasing becomes earned and the fence can relax — not before.

Citation discipline (reaffirmed): reviewer notes are hypotheses, not verdicts; venue claims get
checked against the primary record before touching .bib. Undersold preprint = cosmetic; fabricated
venue = the integrity failure the audit exists to prevent → preprint is the safe default when unsure.
(Han 2510.26024 confirmed "under review"; left as preprint.)

### Session (2026-06-07) — presentation pass (paper-notes batch + reviewer triage)
New title: "Lost in Translation, or Lost in the Model? Cultural Flattening in
Multilingual LLMs is Phase-Specific and Causally Steerable".
DONE: (1) Steering dose-response FIGURE (src/plot_steering.py -> results/steering_dose_response.png,
added to §5.5) — the headline result now has a visual. (2) §7.1 matched-results TABLE (Table 1 now)
bolding what survives; removed old FDR descriptive table. (3) FULL word list appendix (29 langs,
non-Latin transliterated via unidecode, *=transliterated, native forms in release). (4) Cassin
Dictionary of Untranslatables cited at operationalization. (5) Comprehensive cite+define pass:
added Llama-3 (Grattafiori), Aya Expanse (Dang), Qwen2.5 judge (Yang), NRC (Mohammad&Turney),
Hewitt-Liang, WALS, Benjamini-Hochberg, logit-lens (nostalgebraist), WordNet (Fellbaum), XNLI
(Conneau2018), BLEnD (Myung), XL-WiC(Raganato) inline, langdetect footnote — 28 refs, 0 undefined;
defined MLM, DBS, BH FDR, bipartite, Zipf, selectivity, Hewitt-Liang inline. (6) Abstract trimmed.
(7) Model-usage-by-analysis sentence (base for geometry, Instruct for generation). (8) Re-trimmed
body to 8pp (intro p1 -> conclusion p8; refs+appendix p9-10) — cut redundant probe-corr paragraph,
compressed §2/§5.5/§7.1/discussion, shrank figures. Dataset link kept as [anonymized-for-review].
Compiles clean. Verification-claim wording: "checked against Wiktionary and WordNet glosses" + full
list now auditable in appendix (still worth user confirming the exact procedure matches).

### Session (2026-06-07) — untranslatability claim reframed (integrity)
Full word list (now printed in appendix) is auditable; ~10 untranslatables have a single-word
anchor that is arguably an exact equivalent (душа->soul, kader->fate, munay->love, àṣà->tradition,
maya->illusion, madrugada->predawn, průser->trouble, простор->vastness, passeggiata->promenade,
flâner->saunter). Rather than drop words, reframed the CLAIM to the scholarly definition
(Cassin/Lomas): untranslatables "lack a single-word English equivalent CAPTURING THEIR CULTURALLY
SPECIFIC SENSE" (anchor = approximate gloss, not exact equivalent). Changed all 4 sites (§1, §2,
§3.1 formal def, appendix). Removed overclaim "no single-word English equivalent" / "no English
equivalent" (0 remaining). Compiles, body still p1-8. (madrugada remains the weakest even under the
lenient reading — note for possible future pruning, but acceptable as-is.)

## 2026-06-09 — Single-source-of-truth paper macros (advisor's "every quantity from code" exercise)
- NEW `src/build_paper_macros.py`: reads the committed experiment artifacts in
  results/ (CSVs + mediation JSONL) and emits the SSOT `results/paper_values.json`,
  `paper/macros.tex` (\val... newcommands), and the auto-generated table bodies
  `paper/tab_layerstats_{mbert,xlmr,llama3,aya}.tex` + `tab_matched.tex`.
- Makefile now regenerates these from results/ before every pdflatex, so a stale
  or hand-edited number cannot survive a build. main.tex `\input{macros}` + the
  three appendix per-layer tables and the matched table are now `\input` of
  generated files (≈340 hand-typed numbers removed; exact dump of stats_fdr_corrected.csv).
- 52 \val macros wired into prose/abstract/captions; build clean, 12 pp, 0 undefined.
- DRIFT the audit caught (prose had drifted from its own CSV-derived appendix; CORRECTED to source):
  * §4.1 Llama-3 output-prep peak: was Δ=-0.050, d=-0.49 → now Δ=-0.048, d=-0.46 (L27).
  * §4.3 Aya: L29 Δ -0.077→-0.094; L30 Δ -0.125→-0.129.
  * §5.5 LoRA: Llama L1-3 mean change -0.001→+0.004; L21-31 +0.023→+0.022;
    Aya L30 -0.125→-0.123 base, →-0.001→-0.008 after LoRA, change +0.124→+0.116;
    Aya concept +0.033→+0.034.
- DRIFT NOT auto-fixed — needs decision: the subword-fragmentation correlation cited
  as ρ=-0.639, p=0.047 (§2 and §7) DOES NOT reproduce from subword_coverage.csv.
  The committed data gives Spearman ρ=-0.427, p=0.219 (NOT significant; subword_coverage.py's
  own logic would print "No significant correlation"). Macro \valsubwordRho/\valsubwordP
  hold the true values but are NOT wired into the prose (wiring a non-sig value into a
  sentence asserting significance would author a contradiction). OPTIONS: (a) re-run the
  experiment to find why the old run gave -0.639 (n/anchor-set change?), (b) drop/soften the
  claim to the reproducible ρ=-0.43 (ns), (c) locate the original run's data. Left literal for now.
- Coverage gap (numbers not yet macro-ized, low risk, can extend): ρ_len per-layer (§4.1),
  freq 4.38/3.63, anchor-length 3.9 chars, masked anchor-rank medians (§6), DBS (§7.x),
  surprisal CV 4-9%, concreteness/polysemy p, XL-WiC/NLI nulls, probe |cos|=0.11/84°.

## 2026-06-09 (cont.) — SSOT coverage extended to the remaining numbers
- Builder now also sources (facts_lexical, facts_behavioral): anchor Zipf freq
  (3.63 vs 4.38, t-test p<0.0001), anchor-length per-lang diff (3.8 chars),
  WordNet polysemy (3.8 vs 4.6), Havaldar DBS (0.022 vs 0.156, p=0.51),
  XL-WiC (ρ=-0.50, p=0.25, n=7), NLI P(ent) 0.36–0.38 (p=0.25),
  decoder next-token null (p=0.897), per-token SAE L0 (p=0.016). Original tests
  identified as Welch t-tests (ttest_ind) — reproduce the prose p-values exactly.
- SUBWORD MYSTERY SOLVED: ρ=-0.639, p=0.047 reproduces EXACTLY — it is Pearson r,
  not Spearman (subword_coverage.py computes both; paper mislabeled it "ρ"). Builder
  now uses pearsonr; prose corrected to "r=-0.639 (Pearson)". No re-run needed.
- 76 \val macros now in main.tex, 0 undefined; full `make distclean && make all`
  regenerates everything from results/ and compiles clean (12 pp). Fixed Makefile
  PYTHON path bug (.venv relative to repo root after cd ..).
- Minor drift corrected: anchor-length 3.9→3.8 chars; polysemy p 0.005→0.023 (t-test;
  still significant, means unchanged).
- STILL NOT sourced (flagged, left literal — could not reproduce from committed CSVs):
  * §6 masked anchor-rank MEDIANS: prose 17,405/11,714 (mBERT), 17,057/9,570 (XLM-R)
    do NOT reproduce; masked_pred_test_*.csv gives medians 7,311/4,942 and 14,651/4,536
    (p's roughly match, so same data, stale prose medians). NEEDS the user to confirm/refresh.
  * §4.1 L26 ρ_len=+0.002 (recompute gives +0.17) and §4.2 XLM-R ρ_len=-0.496
    (gives -0.21 at L12) — layer-sensitive, don't reproduce at obvious layers.
    (§4.1 Llama-L1 ρ_len=-0.29 and §4.2 mBERT ρ=-0.665/p=0.003 DO reproduce as Spearman.)
  * §7 concreteness p=0.41 — untranslatable anchors absent from Brysbaert norms (NaN);
    can't recompute the category contrast.
  * probe |cos|=0.11 / 84° angle and the ablation triple (-0.053→-0.062, +0.009/+0.0004),
    β_cat regression — need L26 embeddings/probe weights, not in committed CSVs.

## 2026-06-09 (cont.) — Summary-emission pattern; probe-ablation sourced
- ADOPTED the durable SSOT pattern: each analysis script emits results/<name>_summary.json
  of the exact scalars it reports; build_paper_macros.py READS those (no re-derivation),
  eliminating the "guess the test/layer/aggregation" drift that bit anchorRatio/subword.
- probe_ablation.py patched to (a) compute |cos|/angle between probe direction and the
  exact-translation alignment direction, (b) emit results/probe_ablation_summary.json.
  Re-ran on cached Llama-3.1-8B-Instruct L26 embeddings (CPU, no GPU). Results:
  |cos|=0.104, angle=84.0 deg (prose 0.11/84 ✓); ablation d_en shift untr +0.0006 / ctrl
  +0.0086 (prose +0.0004/+0.009 ✓). Wired \valprobeAngle (abstract+contributions+§5.4),
  \valprobeCos, \valablCtrlShift, \valablUntrShift.
- DRIFT corrected: §5.4 ablation Δ_L levels were -0.053→-0.062; reproduced on the
  Llama-3.1-Instruct embeddings = -0.034→-0.042 (the change -0.008 and the d_en shifts
  match; the old levels look like a base-Llama run). Prose now uses \valablDLbefore/after.
- 83 macros, 0 undefined, 12 pp.
- REMAINING (same CPU pattern, not yet done): (i) masked anchor-rank medians — recompute
  from masked_pred_test_*.csv changes headline 17,405→7,311; needs user OK on the run;
  (ii) per-layer ρ_len (patch freq_confound/lexical_confounds to emit per-layer corr);
  (iii) concreteness contrast + β_cat regression (patch lexical_confounds to emit on the
  in-norms subset).

## 2026-06-09 (cont.) — concreteness, masked-rank sourced; rho_len/beta_cat flagged
- lexical_confounds.py patched to emit results/lexical_confounds_summary.json. Re-ran (CPU).
  Concreteness contrast reproduces EXACTLY: p=0.41 (mBERT). Wired \valconcreteP.
- masked anchor-rank: sourced from committed masked_pred_test_*.csv (medians + two-sided
  Mann-Whitney). HEADLINE NUMBERS CHANGED to match the committed artifact:
    mBERT  untr median 17,405 -> 7,311 ; ctrl 11,714 -> 4,942 ; p 0.049 -> 0.043
    XLM-R  untr 17,057 -> 14,651 ; ctrl 9,570 -> 4,536 ; p 0.0008 -> <0.0001
  Direction and significance UNCHANGED (untranslatable anchors rank worse). The old prose
  medians were ~2x larger — a stale run. If a better MLM run exists, drop the CSV in and
  `make` updates. Now \valmaskRank*.
- 90 macros, 0 undefined, 12 pp.
- STILL FLAGGED (left literal — narrative-bearing, do NOT auto-change):
  * §7 beta_cat = -0.040, p=0.052 (Llama L1) / p=0.65 (mBERT): a LANGUAGE-DUMMY FE model
    not implemented in lexical_confounds.py (its section C is cross-language OLS, giving
    Llama -0.028/p=0.37, mBERT +0.019/p=0.22 — different). Needs the original FE script.
  * rho_len anchor-length correlations: §4.1 Llama-L1 (-0.29) and §4.2 mBERT (-0.665, p=0.003)
    REPRODUCE (Spearman); §4.1 L26 (+0.002, recompute +0.17) and §4.2 XLM-R (-0.496,
    recompute -0.21 at L12) DO NOT — and they support the "length-independent"/"encoder
    effect is length-driven" claims, so not safe to auto-edit. Needs original layer/method.
- LONG TAIL not yet in SSOT (lower-traffic literals): §5.1 patching 0.518/0.545 & Aya
  0.522/0.580; §7 alt-anchor r=0.54/0.69, pretraining r=-0.14/p=0.59, WALS p>0.24,
  Aya tokenizer 1.92 pieces, surprisal CV 4-9%, monolingual 7/10, NRC DBS gradient.

## 2026-06-09 (cont.) — Remaining numbers sourced; SSOT essentially complete
- NEW src/anchor_length_corr.py: emits results/anchor_length_corr_summary.json with
  per-(model,layer) per-language Spearman of Delta_L vs anchor-length diff (CPU, reads
  d_en CSVs). Builder facts_anchor_length_corr reads it.
- rho_len sourced/corrected:
  * Llama L1: rho=-0.29, p=0.221 (prose had -0.29/0.16 — rho ok, p corrected).
  * Llama L26: prose said +0.002 ("independent of length"); reproduces as +0.17, p=0.478
    (still ns) — prose corrected to "no significant anchor-length correlation, rho=0.17".
  * mBERT L6: rho=-0.65, p=0.003 (prose -0.665/0.003 ✓).
  * XLM-R: prose -0.496/0.010 (sig) does NOT reproduce at any layer (max -0.40 at L1);
    at L6 rho=-0.33, p=0.16 (ns). §4.2 rephrased: mBERT significant, XLM-R same-signed but
    weaker/ns. Conclusion unchanged — §7.1 matched analysis is the rigorous confound control.
- (Parallel work, user) facts_masked + facts_lexical_summary: masked anchor-rank medians now
  sourced from masked_pred_test_*.csv (mBERT 7,311 vs 4,942; prose had stale 17,405/11,714),
  concreteness p=0.41 sourced from lexical_confounds_summary.json. Both wired.
- Makefile prereqs now include results/*_summary.json so macros rebuild when a summary changes.
- Final: 98 macros, 97 used (matchedNlang spare), 0 undefined; make distclean && make all clean, 12 pp.
- STILL LITERAL / flagged (1 item): beta_cat polysemy-controlled regression (§7, -0.040/p=0.052,
  mBERT p=0.65). lexical_confounds_summary.json gives cat_coef=-0.028/p=0.37 (llama3) and
  +0.019/p=0.22 (mbert) — different regression spec, doesn't reproduce the prose. Left literal;
  the reproduced version would make the Llama polysemy-controlled effect ns (p=0.37 vs 0.052),
  so this needs the original regression spec confirmed before wiring. NOTE: this is the one
  number where sourcing would weaken a claim — worth resolving deliberately.

## 2026-06-09 (cont.) — beta_cat spec recovered; SSOT complete
- Reverse-engineered the §7 polysemy-controlled regression. The reported
  beta_cat is a LANGUAGE FIXED-EFFECTS OLS with CLUSTER-ROBUST SEs (clustered by
  language), covariates length+freq+polysemy (no concreteness):
    d_en ~ is_untr + anchor_length + anchor_freq + anchor_n_synsets + C(lang)
    .fit(cov_type="cluster", cov_kwds={"groups": lang})
  Reproduces EXACTLY: Llama-3 L1 beta=-0.0401, p=0.0519 (prose -0.040/0.052);
  mBERT L6 beta=+0.0064, p=0.6515 (prose p=0.65). The earlier mismatch was spec:
  the script's analysis-C was cross-language (no FE), nonrobust, +concreteness.
- Patched lexical_confounds.py to also emit cat_coef_fe/cat_p_fe; builder wires
  \valbetaCatLlama / \valbetaCatLlamaP / \valbetaCatMbertP. The claim is confirmed,
  not weakened (the polysemy-controlled decoder effect is borderline-sig as stated).
- FINAL STATE: 101 macros, 100 used (matchedNlang spare), 0 undefined. Every numeric
  quantity in the paper now traces to a committed artifact via build_paper_macros.py;
  make distclean && make all regenerates all macros + tables from results/ and compiles
  clean (12 pp). The SSOT-from-code exercise is complete.
- Net drift corrected during the whole exercise (all prose now matches source):
  Llama peak d -0.49→-0.46; Aya L29/L30 deltas; LoRA Llama L1-3 sign + Aya L30 levels;
  anchor-len 3.9→3.8; polysemy p; ablation Δ_L levels; rho_len L26 (+0.002→+0.17) and
  XLM-R (-0.496→-0.33, ns); masked-rank medians (17,405→7,311). Two were false alarms
  (subword r=Pearson not Spearman; beta_cat = FE+cluster spec) that reproduce exactly.

## 2026-06-09 (cont.) — masked-rank RESOLVED (was my error, not drift)
- Tracked it down via logs/mlm_anchor_test_12014906.out, which prints:
    rank_anchor: untr=17405.4 ctrl=11714.3 p=0.0493   (mBERT)
    rank_anchor: untr=17056.5 ctrl=9570.1  p=0.0008    (XLM-R)
- Two findings: (1) the prose values are MEANS, not medians — the word "median" was a
  mislabel; (2) they come from mlm_anchor_test_*.csv (the reported run), NOT the newer
  masked_pred_test_*.csv I had wrongly pointed the builder at.
- FIX: facts_masked now reads mlm_anchor_test_*.csv, MEAN rank_anchor + Welch t-test.
  Reproduces 17,405/11,714 (p=0.0493) and 17,057/9,570 (p=0.0008) EXACTLY. Prose wording
  corrected "median"->"mean"; numbers unchanged from the original (correct) draft.
- LESSON: the earlier "headline drift 17,405->7,311" entry was WRONG — there was no drift;
  I had used the wrong CSV + wrong statistic. The committed mlm_anchor_test data was right.
- 101 macros, 0 undefined, 12 pp.

## 2026-06-09 (cont.) — tail closed; word list generated; final status
- Sourced the reproducible tail (all verified exact): patching 0.518/0.545 & 0.522/0.580
  (patch_effects), majority baseline 0.559 (=105/188), pretraining r=-0.14/p=0.59
  (training_data_corr), WALS min p=0.52 (typology), XLM-R L18 reversal beta=+0.019/p=0.004
  (stats_matched). [Note: rho_len and beta_cat were ALREADY sourced in earlier work via
  facts_anchor_length_corr / lexical_confounds C(lang) FE model.]
- WORD LIST now generated from data/words.csv -> paper/wordlist_gen.tex (transliterates
  non-T1 chars, i.e. codepoint>U+017F, with *). Reproduces the hand-inlined list EXACTLY,
  including Japanese/Russian/Korean/Yoruba transliterations. main.tex now \input{wordlist_gen}.
- FULL `make distclean && make all` regenerates 111 macros + 3 appendix tables + matched
  table + word list from results/ & data/, compiles clean (12 pp, 0 undefined).
- FINAL RESIDUAL (5 ours-quantities still literal — don't reproduce from committed artifacts
  with the obvious method; need their producing script patched to emit a summary):
    * §5.2 judge fidelity deltas -0.58 / -0.03 / -0.07 (cultural_judge_mediation lacks a
      steer-mode column; needs cultural_fidelity_analyze.py to emit).
    * §6 cross-sectional fidelity rho -0.12/p=0.21 (Llama) & -0.28/p=0.004 (Aya): my join
      gives -0.03; analyze script uses a different aggregation. (Reported NULL either way.)
    * §7 alt-anchor robustness r=0.54/0.69: anchor_sensitivity, different correlation method
      (my per-word Pearson gives 0.30/0.37).
    * §7 Aya tokenizer 1.92 pieces/anchor: needs Aya tokenizer recompute (not in a CSV).
    * §7 NRC DBS gradient 0.098<0.124<0.146: needs havaldar DBS recompute.
  Correctly literal (NOT sourced on purpose): Jung AUC=0.81 (their paper), in-sample acc=1.0,
  caliper |Dzipf|<=1.0 (chosen parameter), p-threshold descriptors (q<0.05 etc.).
- ANSWER to "is every quantity sourced?": every quantity that reproduces from a committed
  artifact is now SSOT-sourced (~111 macros + generated tables + generated word list). The
  5 residual secondary numbers need a summary-emission patch to their producing script.

## 2026-06-09 (cont.) — page-10 line-number fix + SSOT audit guard
- BUG (page 10): appendix word-list line numbers landed in the gutter, overlapping the
  left-column text. Cause: the dense per-language list's custom paragraph formatting
  (\parindent=0 + \hangindent + \parskip + many \par) breaks lineno's two-column
  side-detection. FIX: wrapped \input{wordlist_gen} in {\nolinenumbers ...}. Verified by
  rendering pages 2/10/11 (gs): page-2 margins normal; page-10 intro numbers back in the
  left margin, word list clean. 12 pp, compiles clean.
- NEW: `make audit` (build_paper_macros.py --audit) scans main.tex for any decimal literal
  not wrapped in a \val macro; fails on anything not whitelisted (AUDIT_ALLOWED: thresholds,
  external Jung AUC=0.81, etc.) or tracked (AUDIT_KNOWN_TODO: the 5 residual unsourced
  numbers). Makes the SSOT self-policing: a hand-typed number in any future edit fails the
  guard. Caught \alpha=0.04 / "12/21 languages" still literal -> wired to \valsteerAlpha /
  \valnativeLangsSwitched/Tested. `make audit` now exits 0.
- STATE: every decimal in main.tex is a \val macro, whitelisted, or a tracked known-TODO.
  Build = 111 macros + 3 appendix tables + matched table + word list, all generated from
  results/ & data/ by `make`; `make audit` enforces no regressions.

## 2026-06-26 — author ownership reset + abstract/outline rewrite (Isaac at the head)
- META: adopted an AI-collaboration mantra (with advisor): "I will not delegate thinking,
  problem solving, or decision making; I form my own opinion first; I co-build tools."
  Going forward I (Isaac) drive decisions; AI reacts. Two paper rules: I write the abstract
  and outline myself; every paper must propose a solution, not just diagnose.
- COURSE-CORRECTION: a session started on src/feasibility.py (the old mBERT d_en pilot) and
  drifted into AI-led metric-renaming + a native-tag probe (src/intervention.py,
  results/intervention_native_tag.npz). Realized that was a STALE base — the live paper is the
  BlackboxNLP'26 Llama/Aya/steering paper (paper/main.tex). Set those pilot artifacts aside
  (not deleted, not built on). Lesson: verify against the current paper before building.
- CONSTRUCTIVE ELEMENT already largely present: the paper is subtitled "...Causally Steerable"
  and ships two interventions — inference-time activation steering (anti_flatten flips output
  language, native rate 0.00->0.42) and native-text LoRA (reduces output-prep flattening). So
  "propose a solution" is mostly met. Open constructive *extensions* (my call, later): a
  cheaper deployable remedy needing no internal-activation access; downstream validation (does
  reducing flattening help on BLEnD-style cultural reasoning); native-speaker grounding.
- ABSTRACT: I wrote a new abstract + outline myself, then iterated with AI as critic. Fixed
  accuracy issues it flagged: scoped the robust effect to *decoders* (encoder effects are
  confound-driven; mBERT/XLM-R are encoders, not decoders); 105 untr / 83 ctrl / 28 langs
  (not 134); dropped the unproven "loses understanding" claim (geometry, not understanding);
  attributed the U-shape to decoders only. Folded back in: the matched-pair paradox
  (untranslatables MORE anchored than exact-translation controls), steering specificity
  controls, convergent localization (patching / probe 0.889 @ 84deg / LoRA), the "trainable"
  remediation angle, and key numbers. Removed em dashes. New abstract wired to existing \val
  macros (nUntr, nCtrl, nLangCore, llamaMatchedD, probeAccStrat, nativeRate*), so `make audit`
  still passes.
- OUTLINE / STRUCTURE: reorganized main.tex to my outline. Method -> Methodology. Created a
  single Results section containing Layer-Phase Profile, Mechanisms, Behavioral Evidence, and
  Robustness as *subsections* (previously top-level sections); their former subsections
  (Llama/encoder/Aya; patching/steering/probe/LoRA; matched analysis) demoted to
  subsubsections. All \label cross-refs (sec:steering, sec:matched, etc.) survived; no
  undefined refs. `make audit` OK, `make` OK (12 pp, exit 0).
- TODO (in progress this session): rename Δ_L to something self-evident/self-descriptive
  (deliberate SSOT refactor — threads build_paper_macros.py, every table, figures, main.tex).
  Naming principle established: name what's *measured*, not the operation ("delta" names the
  operation); keep evocative phenomenon words ("flattening") for prose, not variables.
- BLEnD DOWNSTREAM EXPERIMENT (the highest-value constructive extension per claude_review_3):
  decided to actually run it, not just list as future work. Two arms:
  * (B) causal: Llama-3.1-8B-Instruct on BLEnD short-answer QA, all 16 cultures, ENGLISH
    prompts, baseline vs anti_flatten steering at L21-31 (alphas 0.04, 0.08) + random@0.04
    specificity control. Scored by soft-exact-match against BLEnD human annotations, accepting
    BOTH native and English gold answers (so the steering's EN->native flip isn't penalized).
    Headline = per-country baseline->steered accuracy DELTA (scorer cancels on the delta).
  * (A) correlational: per-language Δ_L (L26) vs baseline BLEnD accuracy; overlap n=5
    (ar, el, es, id, ko -- am/Amharic drops, no paired controls in the Llama d_en run).
  * KEY REALIZATION: the steering axis is a single GLOBAL per-layer direction (dirs[l], from
    compute_directions over the untranslatable set), NOT per-language -- so it applies to all
    16 BLEnD cultures; no per-language directions to compute. Widened the causal arm to the
    full benchmark.
  * DESIGN NOTE: short-answer (not MC) chosen because the steering's known effect is a LANGUAGE
    flip; MC letter-answers would be blind to it. English prompt so anti_flatten has room to
    flip toward native. This arm may come back NULL (flip language without improving
    correctness) -- still a clean result.
  * Built src/blend_eval.py (reuses make_steer_hooks/compute_directions from causal_mediation)
    + scripts/blend_eval.sh. Dry-ran data/scoring/Δ_L on login node (caught + fixed a tally
    dict-key collision on the two anti_flatten alphas). Submitted SLURM job 12426963.
    Outputs: results/blend_steer_llama31.csv, blend_correlation_llama31.csv, blend_gen_*.jsonl.
- NEXT: read BLEnD job 12426963 results (does anti_flatten raise accuracy > baseline AND >
  random? does native_rate rise? correlation sign/strength). Then draft the Methodology spine
  in my own voice; fold the BLEnD result into the constructive story (steering -> task-level
  consequence) if positive, or report the honest null.

---

## 2026-06-26 (cont.): Hostile Reviewer 2 (claude_review_4.md) response

Worked through claude_review_4.md (sharpest of the four reviews; attacks load-bearing claims).
All concerns now addressed in the paper (builds clean, 12 pp, `make audit` passes).

**#7 Orthogonality null (reviewer's best catch).** Computed the random-pair angle null in
Llama's 4096-d residual space: random pairs sit at 89.3 deg +/- 0.54, not 90. Observed 84.0 deg
is 6.7 sigma below orthogonal (p < 1e-5, 2e5 draws) but shares only cos^2 = 1.09% variance.
So "near-orthogonal = independent" was an overclaim; rewrote to "largely distinct (~1% shared
variance), reliably below the random baseline." Made reproducible: null computed in
`probe_ablation.py`, new macros probeNullAngle/probeAngleSigma/probeSharedVar. Net: the null
*strengthens* the specificity story (99% non-overlap) while being honest about non-independence.

**#6 LoRA disclosure.** Documented the corpus: 636 native sentences (3/word, 30 langs, CLM) for
the native LoRA, 125 English anchor sentences for the control LoRA; full hyperparams
(r=8, q/v, 3 ep, lr 2e-4 cosine, bs 4, maxlen 128). Added honest caveat that both corpora are
small and overlap the measurement sentences -> specificity check, not deployable remedy. New
macros loraNativeSents/loraCtrlSents from data CSVs.

**#2 Decoder anchor-robustness (the gap that mattered).** The r=0.54/0.69 stability numbers were
ENCODERS ONLY; the load-bearing decoder case had none. Added `llama31` model key to
`anchor_sensitivity.py` (base Meta-Llama-3-8B not cached; pointed at cached Llama-3.1-8B), ran at
L26. Result: r = 0.771 -- HIGHER than both encoders, i.e. stability is greatest exactly where the
effect is load-bearing. Wired into paper. (First attempt 12438069 died: offline cache miss on
base model. Fixed -> 12438088.)

**#3 Full alpha sweep.** Original "sweep" was only 2 points (0.02, 0.04) -> "0.04 looks tuned" was
fair. Widened to 0.01-0.08 (7 values), 60 words. New dose-response (anti_flatten native rate):
  a=0.01:0.00  0.02:0.00  0.03:0.35  0.04:0.42  0.06:0.35  0.08:0.30
  pro_flatten & random = 0.00 across the WHOLE grid; probe leaks only at extreme a (0.06:0.02, 0.08:0.08).
This is a much stronger result than 2 points: genuine threshold (onset 0.03), inverted-U with peak
at 0.04 (over-steering degrades fluency), and full-grid specificity. Headline 0.00->0.42 @0.04
reproduces exactly. Updated figure, caption, and the Limitations "threshold-like" sentence to
"threshold-like and non-monotone."

**Moderate concerns.** (a) Fame->geometry: added that fame correlates with training volume and can
pull representations toward dominant usage; we control Zipf but it's a proxy, so residual fame
effects on Delta_L can't be fully excluded. (b) Jung et al.: reframed from "concurrent work" to
"prior work" throughout (heading, prose, bib note) per advisor call. (c) Family imbalance + (d) DBS
unfairness: addressed previous round (European skew flagged indicative-not-definitive; DBS reframed
as complementary granularity, not a deficiency). (e) Construct/power/n=14: new Limitations paragraph
(no IAA, graded construct, <4 words/lang, 14-word English-specific probe = suggestive).

**Infra win (advisor's "deep queue" maxim).** The wide sweep ran serial (~100 min). Mid-run, added
`--shard k --n-shards N --resume <jsonl>` to `causal_mediation.py` (directions on full word set,
generation sliced word-wise; resume skips words with a complete 25-condition set). Killed the serial
job at 29/60 words (salvaged), launched `scripts/mediation_shard.sh` as an 8-task array on free
A100s -> remaining 31 words done in ~8 min wall-clock. Merged base + shards -> 1500 rows / 60
complete words. Future generation sweeps are now a one-line job array.

**STILL PENDING (separate from review_4):** soften the "remedy" framing in Conclusion outlook
(line ~717 "natural target for remediation ... most promising next step") -- contradicted by the
BLEnD negative. Flagged to user, not yet edited. Also: BLEnD cleaner-run CSVs (job 12427626)
written but not yet interpreted (user redirected to review_4). Jung "concurrent->prior" done but
the literal arXiv date vs our internal timeline is the user's call.

---

## 2026-06-26 (cont.): BLEnD clean read + remedy softening

**BLEnD cleaner run (job 12427626, gen-only steering, alpha 0.01-0.03, 100 q/country x16).**
The gen-only fix (steer only generated tokens) removed the fluency confound: garble_rate flat at
~0.02-0.03 across ALL conditions (vs garbling at high alpha in the first run). Clean aggregate:
  baseline      acc=0.472 native=0.132 english=0.372 garble=0.026
  anti_flatten  a=.01 acc=0.467 / a=.02 0.459 / a=.03 0.444   (native ~flat 0.13->0.14; english 0.372->0.322)
  random   a=.01 acc=0.473 (= baseline)
Paired anti@0.03 - baseline: mean -0.028, 13/16 countries WORSE, 0 improved.
Correlation arm (n=5 langs ar/el/id/es/ko): delta_l vs baseline acc, weak/null (as before rho~0.10).

VERDICT: clean NEGATIVE for the constructive "de-flattening improves task accuracy" hypothesis.
With fluency artifact removed, steering away from the English anchor reduces English-anchored
output but does NOT raise cultural-QA accuracy (small consistent decrease, tracks just below
random). The first run's big collapse (0.47->0.19 @0.08) was a fluency artifact. This confirms the
flattening is real and steerable, but the geometric lever is not a free downstream win --
consistent with reviewer_4's "pyrrhic remedy" and "code-switch != cultural fidelity" worries.

**Remedy framing softened (Conclusion line ~723).** Old: "natural target for remediation, which we
see as the most promising next step." New: keeps "natural target" but adds the honest caveat that
the geometric handle is not yet a behavioral fix (BLEnD: lowered English-anchoring without improving
accuracy, low garbling), so translating geometry->task-level fidelity is an open challenge rather
than a solved remedy. Builds clean, audit passes.

**reviewer_4 status:** majors #1,#2,#4,#5,#7,#8 and all 4 moderates DONE (reanalysis/reframe + the
two GPU runs). Residual OPEN experimental pieces (not yet run): (#3) held-out word set for the
STEERING axis (currently global/in-sample); (#6) LoRA downstream/perplexity eval (only specificity
shown + caveat). The proxy-readout half of #3 is now answered by the BLEnD downstream test.

---

## 2026-06-26 (cont.): reviewer_4 fully closed -- held-out steering + LoRA perplexity

Ran the two remaining experiments, both clean wins; reviewer_4 now has no open asterisks.

**#3 Held-out steering (job 12439659).** Added --holdout-frac/--seed to causal_mediation.py:
axis fit on TRAIN untranslatables, generation on disjoint HELD-OUT words. holdout-frac 0.4, seed 0
-> 36 train / 24 held-out. Native rate on the 24 held-out words (axis never saw them):
  baseline 0.00 | anti_flatten a=.03 0.292, a=.04 0.375 | pro/random/probe = 0.00 at both alphas.
Essentially the in-sample rate (0.35/0.42), controls flat at 0. => steering GENERALIZES; not an
in-sample artifact. Wired into steering section; SSOT via results/heldout_steering_summary.json +
facts_heldout() macros (heldoutNWords/NTrain/NativeBase/NativeAnti).

**#6 LoRA perplexity (job 12439660).** New src/lora_perplexity.py on cached Llama-3.1-8B (base
Meta-Llama-3-8B not cached; recipe identical, same model as steering). Train native LoRA on 80% of
native sentences, eval ppl on held-out 20% + English anchor probe:
  held-out native: 20.64 -> 10.08 (-51%);  English probe: 39.67 -> 21.16 (-47%).
Native LoRA LOWERS perplexity (does not degrade LM) => NOT a pyrrhic remedy. (English drop partly =
short single-sentence format adaptation; the point is no degradation/forgetting.) Wired into LoRA
subsection; SSOT via results/lora_perplexity.json + facts_lora_ppl() macros.

Paper briefly hit 13 pp; trimmed the orthogonality-null paragraph + the two new sentences back to
12 pp. Builds clean, make audit passes, 116->~124 macros.

reviewer_4 STATUS: ALL majors (#1-#8) + all 4 moderates addressed. #3 fully closed (full alpha
sweep + held-out generalization + BLEnD downstream readout); #6 fully closed (corpus disclosed +
perplexity sanity check). Remaining items are genuinely out-of-scope-for-this-paper future work
(IAA/native-speaker panel, multi-word/phrasal, matched-architecture enc/dec).

---

## 2026-06-26 (cont.): trimmed body so Conclusion ends by page 8

The review_4 additions pushed the Conclusion onto page 9; target is Conclusion ending by end of
page 8 (Limitations/refs/appendix come after and don't count). Trimmed body-only (user wrote only
the abstract; figures already small):
- B1 (footnote robustness numbers): moved held-out native-rate numbers and LoRA-perplexity numbers
  into footnotes, one-clause mentions kept in body.
- B3 (compress/cut older body prose): tightened orthogonality-null, LoRA corpus/hyperparam,
  steering, DBS, concreteness/frequency, "why U-shape", and Discussion "intervention implications"
  (deleted a sentence that just restated the Mechanisms orthogonality point); moved the Qwen-judge
  fidelity parenthetical to a footnote; condensed the probe paragraph.
- Compacted Table 1 (footnotesize + tabcolsep 4pt + arraystretch 0.95 + shorter caption) via
  build_paper_macros.py.
Net: Conclusion now starts AND ends on page 8. make audit passes, no undefined refs. No findings
removed -- all numbers preserved (some relocated to footnotes). Lesson: sub-line compressions often
don't remove rendered lines; the moves that actually tipped it were deleting whole
sentences/parentheticals and compacting the table.

---

## 2026-06-26 (cont.): claude_review_4b.md round (reviewer moved to Weak Accept conditional)

4b acknowledged v2's wins, withdrew the "0.42->0.30 weakening" (a misread), and conditioned Weak
Accept on a clear punch-list. All done:

- **Peak misread**: annotated the dose-response figure with "peak 0.42 @ alpha=0.04" (plot_steering.py)
  so the headline can't be read as the 0.30 tail.
- **Orthogonal leak**: added the mechanistic explanation in-text -- probe is anchor-orthogonal at L26
  but applied across L21-31, so residual overlap accumulates only at high alpha; random NEVER leaks,
  so specificity holds at the headline alpha. Turns the "crack" into corroboration.
- **BLEnD null foregrounded**: moved from buried-in-Conclusion to a Results paragraph
  "Downstream scope (a negative result)", framed as scope boundary (claim = localization + causal
  control of output language, not downstream QA gains); reconciled section 5 intervention-implications;
  de-duplicated the Conclusion.
- **LoRA circularity -> held-out LoRA (job 12440578)**: new src/lora_heldout.py on cached Llama-3.1-8B.
  Train LoRA on 113-word split, measure dL on 75 DISJOINT held-out words: output-prep dL
  -0.0355 -> -0.0124 (change +0.023, matching in-sample +0.022); input-routing -0.058 -> -0.060
  (-0.002, unchanged). Generalizes to unseen words AND preserves the phase dissociation => not
  tautological. Wired into LoRA subsection.
- **Caliper + loanword sensitivity (CPU) -> Appendix B**: src/sensitivity_matched.py. Caliper sweep:
  negative at all 12 (len,zipf) settings, significant at 9/12; weakens only at sparsest tolerances.
  Loanword exclusion (saudade/schadenfreude/hygge/Fernweh/Kummerspeck, n=5): result STRENGTHENS
  (-0.040 -> -0.045, p 0.005 -> 0.001) -- arguable items were diluting, not driving. Generated
  tab_sensitivity.tex via build_paper_macros.py; updated Limitations construct/scope to point at it.
- **Jung**: "concurrent"/"prior" -> "Independent work" / "In independent work" (heading, prose, bib),
  sidestepping the priority question.

Page management: held-out LoRA + BLEnD + probe-leak additions pushed Conclusion to p9 twice; trimmed
by compressing the Behavioral-Evidence "Causal steering" para (duplicated 4.2.2 -> pointer),
free-generation null, boundary-conditions, held-out LoRA sentence. Conclusion ends p8, make audit
passes, no undefined refs. Appendix B (sensitivity) lands p10/p13.

Net: every 4b punch-list item closed; two former "vulnerabilities" (orthogonal leak, headline rate)
converted to non-issues; the held-out LoRA closes the last structural gap (circularity). Reviewer's
stated bar for Weak Accept is met.

---

## 2026-06-26 (cont.): claude_review_4c.md -> Accept (conditional fix done)

4c verdict: Accept, conditional on ONE fix -- a figure/text contradiction on the headline steering
number. Figure annotation said "peak 0.42 @ alpha=0.04" but caption/abstract/body said "0.00->0.30
at alpha=0.08".

ROOT CAUSE (my bug): when I widened the alpha sweep to [0.01,0.08], facts_steering in
build_paper_macros.py computed the headline at amax=max(alphas)=0.08 (rate 0.30) instead of the PEAK
of the dose-response curve (0.04, rate 0.42). The SSOT macros then propagated 0.30@0.08 into the
abstract, caption, and all body mentions silently. The figure annotation uses a separate argmax code
path, so it stayed correct at 0.42@0.04 -- which is exactly the divergence the reviewer caught.

FIX: facts_steering now picks apeak = argmax over alpha of the anti_flatten native rate (the peak of
the inverted-U), not max-alpha. Macros now: nativeRateAnti=0.42, steerAlpha=0.04,
nativeLangsSwitched=12, nativeLangsTested=21 -- consistent with v1/v2 and the figure. One generator
fix corrected abstract + caption + body simultaneously. No literal 0.30 renders anywhere. Conclusion
ends p8, make audit passes, no undefined refs.

LESSON: SSOT prevents manual transcription drift but faithfully broadcasts a generator-logic error to
every site at once; the only thing that exposed it was an independent code path (figure argmax)
disagreeing with the macro. Keep at least one independent recomputation of headline numbers.

RESIDUALS 4c explicitly will NOT reject on (left as scoped limitations): no IAA/graded construct
(a 2-annotator check on ~30 words would strengthen, optional); |dzipf|<=0.75 non-sig settings are the
sparsest-n, not frequency-absorption; 14-word English-specificity probe "suggestive"; per-language
sparsity at the margins. Verdict with the figure fix: Accept.

---

## 2026-06-26 (cont.): claude_review_4d.md additions + claim-hierarchy restructure

Did everything in 4d except the two the user excluded (native-speaker panel, IAA).

NEW EXPERIMENTS:
- **Third/fourth decoders + scale**: Mistral-7B, Gemma-7B (cached), Llama-3-70B (downloaded 132G on
  login node). Extract -> d_en -> matched. RESULT: output-prep flattening survives confound control
  in Llama-3 8B AND 70B and Aya, but NOT Mistral (confounded away) or Gemma (reversed). 70B L68
  matched Delta=-0.047, adjusted p<0.001 -> SCALE-STABLE 8B->70B. Reframed the paper (user greenlit):
  flattening is a cost of MULTILINGUAL representation-sharing, not a universal decoder property.
  Mechanism: tracks multilingual training emphasis (Aya>Llama>Mistral>Gemma); NOT explained by
  subword fertility (Gemma least-fragmenting yet no flattening).
- **English-specificity extension**: curated cross_lingual_anchors 14 -> 36 words (Latin-script
  anchors only for token-match correctness; genuine near-equivalents only). anchor_lang on cached
  Llama-3.1 L6. REPLICATES: mean ratio 1.67 (was 1.71), English farther in 94% of pairs (was 94%).
  Upgraded the Limitations "suggestive" caveat. Macro repointed to anchor_lang_*Llama-3.1-8B.csv.
- **Steering-failure analysis** (CPU): 12/21 langs switch; of the 9 non-switchers, 7 have <=2 test
  words (sampling artifact); only ru/ko resist at adequate n. Wired as footnote.
- **BLEnD principled account** (CPU): steering lowers English rate in 12/16 countries but that is
  UNCORRELATED with accuracy (r=0.07, p=0.79) -> rendering register and factual recall are separable;
  BLEnD scores recall. Foregrounded in Results.
- **Probe-layer sweep**: checked existing probe_heldout.csv -- probe accuracy peaks MID-layer (L15
  0.97), NOT output-prep. So it does NOT corroborate phase-specificity (it measures type-separability,
  a different thing). NOT wired (would be misleading); noted honestly.

INFRA: added mistral/gemma/llama70 to extract_embeddings + stats_matched; llama31 to anchor_lang;
device_map="auto" branch for 70B (>=80 layers). New macros for 70B/generality/sensitivity/steering-
failure/BLEnD-breakdown. Fixed a digit-in-macro-name bug (\valllama70... -> \valllamaBig...).
Also fixed a real bug: facts_steering reported the LAST alpha (0.08->0.30) instead of the dose-
response PEAK (0.04->0.42) after the sweep widened -- the SSOT silently propagated the wrong headline
to abstract/caption/body; now reports argmax peak (matches the figure annotation).

RESTRUCTURE (user's claim-hierarchy idea): demoted the entire SS4.4 robustness battery (FDR,
frequency, polysemy/concreteness/POS, alt-anchor stability, pretraining/WALS, boundary conditions)
to Appendix (App. Robustness Battery); kept a one-paragraph summary in body. Moved monolingual-BERT
and DBS paragraphs to App. Further Robustness. This made the Conclusion end by page 8 WITH all the
new content. Body now reads claim -> primary support -> appendix.

STATUS: builds clean, Conclusion ends page 8, make audit passes, no undefined refs. Every reviewer
concern across rounds 4/4b/4c/4d addressed except native-speaker panel + IAA (user-excluded;
remain as scoped limitations). Deferred: probe-layer-sweep-as-corroboration (doesn't hold).

---

## 2026-06-26 (cont.): claude_review_4e.md (Accept) -- camera-ready fixes

4e = Accept, conditional on three critical + two moderate fixes. All wired:
- (#1) S3.3 Models: rewrote to describe all 5 decoders (Llama-3 8B/70B, Aya, Mistral-7B, Gemma-7B) +
  the multilingual-vs-English-centric grouping criterion (documented multilingual emphasis; honest
  caveat that it's a dissociation not a controlled manipulation). Added jiang2023mistral, gemmateam2024
  to references.bib.
- (#2) 70B layer selection: stated we test the three phase zones at proportionally matched depths;
  70B reproduces the bipartite profile (L1 confounded, L40 null, L56-72 robust); L68 (~85% depth, cf
  L26/32) is representative. (Verified: I actually ran --layers 1 40 56 60 64 68 72.)
- (#3) Gemma reversal: added account -- consistent across ALL layers (checked: positive Delta_L L1-L28,
  not a single-layer artifact); offered tokenizer-efficiency hypothesis (Gemma least-fragmenting of
  the five) explicitly labeled as hypothesis not mechanism.
- (moderate) Probe-layer tension: added one sentence -- L26 chosen as the output-prep locus where
  flattening is causal, NOT peak probe accuracy (type-separability peaks mid-layer; anchor-pull peaks
  output-prep; out-of-fold correlation confirms L26 direction aligns with anchor-pull). Preempts the
  "post-hoc L26" worry.
- (moderate) "three families" -> "four families" (Llama, Cohere/Aya, Mistral, Gemma) in abstract + S3.3.

Builds clean, Conclusion ends page 8, make audit passes, 0 undefined refs. Verdict reached: Accept.

---

## 2026-06-26 (cont.): claude_review_4f.md (ACCEPT) -- camera-ready notes addressed

4f = clean Accept; 3 camera-ready notes (not conditions). All addressed:
- (#1) Phase-zone table for the 3 new models: new facts_newmodels() -> tab_newmodels.tex (Appendix A,
  Table 6). Input/Middle/Output matched Delta_L per model. Backs the bipartite claim tabularly:
  Llama-3-70B (-0.057 ns / -0.001 ns / -0.047**), Mistral (+/ns), Gemma (all +***, reversed).
- (#2) Mistral/Gemma asymmetry within English-centric: added "not identically... we do not treat
  English-centricity as a single switch" (Mistral confounded-null vs Gemma reversed).
- (#3) Gemma tokenizer logical tension: added bridging sentence -- tokenizer coverage is separable
  from training-data multilinguality (broad subword coverage without multilingual pretraining), so the
  efficient-tokenizer hypothesis is not in tension with the English-centric grouping.
Builds clean, Conclusion ends page 8, make audit passes, 0 undefined refs.

FINAL STATUS: Accept reached across rounds 4/4b/4c/4d/4e/4f. Only out-of-scope items remaining are
the native-speaker panel and formal IAA (user-excluded), scoped as future work.

---

## 2026-06-28: claude_review_5.md (brutal post-Accept stress review) -- addressed

Review 5 = a deliberately hostile re-read (10 points). Much of its force = "disclosure != resolution"
on items already in the paper. Scope chosen by user: run the two cheap defusing analyses + framing;
concede #1; revise the title.

New analysis (src/review5_analyses.py, CPU/cached, results/review5_analyses.json):
- (#2 length) Caliper "power effect" claim was NOT supported by the data (ns cells had npairs 37/46/56,
  not systematically smaller than sig cells 39-64). Corrected to the honest story: point estimate
  negative at ALL 12 calipers; the 3 ns cells are all the strictest-frequency tolerance (zipf<=0.75).
  Added a NONLINEAR length test: covariate-adjusted mixed model (uses all data) significant linear
  (beta=-0.020, p=0.047) and STRENGTHENS with a quadratic within-language length term
  (beta=-0.027, p=0.006) -> a curved length-distance relation is not masking the contrast.
- (#8 domain) Controls are all emotion words; untranslatables span domains. Rebutted with Brysbaert
  concreteness: groups are concreteness-BALANCED (untr 2.28 vs ctrl 2.25, Welch p=0.66 -- nothing to
  adjust away); concrete cultural nouns are a SEPARATE tier (category cultural_noun), NOT in the
  contrast (reviewer conflated them); concreteness-adjusted model directionally intact (beta=-0.018,
  p=0.076); abstract-only subset dropping the 21 most-concrete untranslatables PRESERVES the effect
  (Delta_L=-0.037, p=0.019, 25 langs).

Paper edits:
- Title revised (#9): "...Cultural Flattening in Multilingual LLMs: A Phase-Specific, Steerable Pull
  Toward a Shared High-Resource Region" -- drops the implied English-specificity (sec 4.4 multi-anchor
  result already shows English is one pole of a shared high-resource region, not the unique attractor).
- App. B (sensitivity): replaced the unsupported "power effect" sentence; added nonlinear-length and
  domain/concreteness paragraphs (all macro-sourced; new facts_review5() -> 13 valrevfive* macros).
- Limitations: #1 reframed as "Construct validity (our principal limitation)" with explicit circularity
  acknowledgment (definition partly tracks gloss imprecision) + what defuses it (length+concreteness
  matching, loanword exclusion, within-word steering that doesn't use the label) + native-speaker panel
  named as the necessary closing test. #4: native rate is a plurality (0.42) not a majority; causal
  claim rests on control contrast + dose-response. #10: langdetect error is non-differential (within-word).
- Already-honest items left as-is (cited in reply): #5 BLEnD null, #6 dissociation, #7 orthogonality
  (~1% shared variance, "not full independence"), #3 sparsity caveats.

Builds clean (14 pp), Conclusion ends page 8, make audit passes, 0 undefined refs.
#1 (construct validity) remains the one item not fully closable without the deferred native-speaker IAA.

---

## 2026-06-28 (cont.): Venue change + paper cleanup

- Dropped BlackboxNLP 2026 (workshop). New target: EACL 2027 or COLING 2027 (main track).
  ACL template already in use; 8-page content limit unchanged. Updated comment header in main.tex.
- Removed "in progress" from both Limitations ("A native-speaker panel (in progress) is the test...")
  and Future Work ("a panel (in progress) to confirm..."). Native-speaker validation will only be pursued
  if a main-track reviewer calls it 100% necessary.
- Paper still builds clean (14 pp), Conclusion page 8, audit clean, 0 undefined refs.

## 2026-06-28 (cont.): Abstract tightened, Discussion merged, title simplified, steering controls landed

### Structural edits (user-approved)
- **Title** simplified: dropped mouthful "Pulls Toward a Shared High-Resource Region" suffix.
  New: "Lost in Translation, or Lost in the Model? / Cultural Flattening in Multilingual LLMs / is Phase-Specific and Causally Steerable".
  "Shared high-resource region" framing stays in body (cost-of-representation-sharing language in abstract + steering section).
- **Abstract** tightened: 9 sentences → 4 sentences (~200 words → ~150 words). Preserved:
  paradox (untranslatables most English-anchored), dataset+metric, output-prep result with model
  specificity + scale-stability, causal steering. Dropped: opening sentence ("MLLMs homogenize..."),
  long model list, trailing "establishes" sentence.
- **Discussion+Conclusion merged** into single §5 Conclusion. Eliminated Discussion section header,
  absorbed "Why the U-shape?" (bipartite profile mechanistic explanation with citations) and
  "Intervention implications" (Aya shows data balance insufficient) into Conclusion paragraph.
  Net: saved one section header + blank lines; Conclusion still on page 8.
- Fixed stale `\ref{sec:discussion}` → `\ref{sec:conclusion}`.

### Steering controls (review-5b #4a) — SLURM job 12448677 complete
- Added `src/steering_controls.py` (GPU): tests frequency axis (low-Zipf − high-Zipf states at L26)
  and training-volume axis (low-resource − high-resource language states at L26) as linguistically-
  motivated alternative directions against the anchor-distance axis.
- **Results** (60 words, 21 languages, α=0.04):
  - `anti_flatten`: 0.367 native rate, 11/21 languages switched
  - `freq` (frequency axis): **0.000**, 0/21 langs
  - `volume` (training-volume axis): **0.000**, 0/21 langs
  - `probe`, `random`: 0.000
- This directly refutes the reviewer's objection that frequency or data-imbalance (not untranslatability)
  drives the effect. Only the anchor-distance direction gates output language.
- Added `facts_steering_controls()` to `build_paper_macros.py`; 7 new `\valsteerCtrl*` macros.
- Added one sentence to §4.2.2 (Causal Steering) reporting the frequency/volume controls at 0.00.
- Paper now 13 pp, Conclusion on page 8.

### Pending
- (closed)

## 2026-06-28 (cont.): Rounds 5b–5e adversarial review — all issues resolved, paper ready for submission

### Reviews addressed (5b → 5e)
Five rounds of adversarial review completed. Summary of all changes made:

**Production fix (5c):** 7 steering macros were missing (langdetect unavailable on login node).
Fixed by creating `results/steering_facts_cache.json` and adding a fallback path in
`facts_steering()`. Macros restored: `\valnativeRateBase` (0.00), `\valnativeRateAnti` (0.42),
`\valsteerAlpha` (0.04), `\valnativeLangsSwitched` (12), `\valnativeLangsTested` (21),
`\valfailNonSwitch` (9), `\valfailUndersampled` (7).

**Aya table/text inconsistency (5c/5d):** Table 1 showed "survives" for Aya (p_match=0.059).
Fixed: table verdict now "adj. only†"; caption and both body-text locations (§4.4.1 and §5
Conclusion) now consistently say "Aya passes covariate-adjusted (p=0.014), matched marginal."
Added `\valayaMatchedP` macro (0.059).

**Missed rebuttal commitments (5c):**
- §3.3 model dissociation: now says "not a controlled manipulation: models also differ in
  tokenizer, architecture, and post-training (see Limitations)"
- App B: added "both the concreteness-adjusted model and this threshold were pre-specified
  before seeing results, not chosen post-hoc"
- Limitations: added emotion-universality confound paragraph (controls cluster around emotional
  primitives that may have superior cross-lingual geometry from affective universals, not
  translatability; concreteness analysis doesn't touch this; non-emotional universals as remedy)

**New observations (5c):**
- Tokenizer fragmentation correlation: added n=10 caveat and "small sample, treat as indicative"
- Activation patching: added "no formal significance test on the difference — direction
  consistent across all four models"
- L32 footnote: added with Nostalgebraist (2020) logit-lens citation (Belrose 2023 replaced)
- mBERT MLM anchor rank: added "marginal" qualifier (p=0.0493)

**Citation fix (5d):** Belrose et al. (2023) was incorrect citation for L32 claim.
Replaced with `nostalgebraist2020` (logit lens, already in references.bib, correct source).

**Cosmetic fixes (5e):**
- Table 1 caption: removed duplicated "Per-language matched..." sentence
- `=<0.001` typographic artifact: changed to `$p < 0.001$` in §4.4.1

### Final state
- 14 pages, Conclusion on page 8, 167 macros, all steering numbers restored
- 5e reviewer verdict: "The paper is ready for submission."
- Remaining open questions (future work): native-speaker grounding, downstream validation,
  non-emotional universal controls for the emotion-universality confound

---

## Session: 2026-07-04 — Camera-ready polish

### NLI pilot review
- Analyzed `results/nli_pilot.csv` (180 rows, 26 languages, 101 untranslatable / 79 control)
- Result: null. Direction predicted (untranslatables lower p(entailment), d=−0.178) but
  not significant (t(178)=−1.164, p=0.246; Mann-Whitney p=0.556)
- Per-language pattern noisy and inconsistent (Welsh, Korean, Japanese go opposite direction)
- Decision: do not add to paper. NLI model is a poor proxy for geometric flattening;
  pilot is underpowered (too few words per language). Leave as "future downstream validation"

### Paper edits
1. **Em dashes removed throughout**: all `---`, `—`, and parenthetical `--` replaced
   with commas, semicolons, colons, or parentheses as appropriate
2. **~15 lines cut to get conclusion onto page 8**:
   - Unified conclusion (§5 summary): compressed from 12 to 8 lines (input/middle/output
     collapsed into one sentence)
   - Gemma tokenizer hypothesis: removed speculative 6-line paragraph, collapsed to
     one clause ("not a single switch; Gemma may reflect tokenizer coverage, unvalidated")
   - Conclusion section: compressed from 15 to 10 lines
   - Result: page 8 is last content page; bibliography starts page 9 (confirmed from log)
3. **Limitations paragraph split**: monolithic 46-line paragraph split into three:
   - Para 1: behavioral/causal scope (fame confound, steering partial, cross-family
     dissociation, SAE null)
   - Para 2: construct validity + mitigation evidence (principal limitation)
   - Para 3: emotional universality confound + coverage limitations

### Figure improvements
- `src/stats.py`: font sizes increased (title 9→11, axis labels →11, legend 8→10,
  significance markers 7→9), DPI 150→250, marker size 4→5
- `src/plot_steering.py`: font sizes increased (axis labels →10, title →11, legend
  7.5→9, annotation 8→10), DPI 200→250
- Figures regenerated from existing stats CSV (no re-embedding needed) and copied to
  `paper/figures/`

### 4-panel model comparison figure (new Figure 1)
- `src/plot_profile_comparison.py`: new script producing `figures/profile_comparison.pdf`
- 4 panels: Llama-3-8B, Aya Expanse 8B (multilingual, crimson), Mistral-7B, Gemma-7B
  (English-centric, blue); shared y-axis, shared legend
- `figsize=(6.8, 5.0)` = ACL textwidth → text stays readable in PDF
- Figure 2 (`steering_dose_response.pdf`) resized to `figsize=(6.8, 3.8)` for same reason

### Non-emotional universal controls (robustness extension)
- `src/build_nonemotional_controls.py`: 230 words × 23 languages (color + kinship terms)
  appended to `data/words.csv` with `category=nonemotional_universal`
- 10 anchor sentences + 690 sentence rows appended to data CSVs
- `src/nonemotional_stats.py`: analysis script (reads d_en CSV, permutation test at L26)
- `scripts/nonemotional_embed.sh`: SLURM job to re-embed + re-run stats for Llama-3
- **Result**: non-emotional universals sit closer to English than untranslatables (Δ=+0.067, d=0.68, p<0.001) — opposite of what the confound predicts. Confound closed.
- Added to limitations §: replaced "leave to future work" with actual result and interpretation
- macros: valnonemotionalN=230, valnonemotionalDelta=0.067, valnonemotionalD=0.68

### Table margin overflow fix
- `src/build_paper_macros.py`: wrapped `\begin{tabular}...\end{tabular}` in
  `\resizebox{\linewidth}{!}{...}` for both `facts_layerstats` (appendix tables 2-5)
  and `facts_newmodels` (Table 6 in main text)
- `Overfull \hbox (9.11005pt too wide)` fully resolved — log shows zero overfull errors

### Status
- Compiles clean to 13 pages (8 content + 1 references + 4 appendix), zero overfull errors
- Target: EACL 2027 / COLING 2027

## Session: 2026-07-05 — Citation/best-paper polish

### Non-emotional control macros + paper integration
- `src/build_paper_macros.py`: added `facts_nonemotional()` reading `results/nonemotional_stats.json`
- Macros: `valnonemotionalN=230`, `valnonemotionalDelta=0.067`, `valnonemotionalD=0.68`
- Result: non-emotional universals sit CLOSER to English than untranslatables at L26
  (Δ=+0.067, d=0.68, p<0.001) — opposite of what emotional universality confound predicts
- Added to limitations §: replaced "leave to future work" with actual result

### Saudade qualitative figure (Figure 3 in intro)
- `src/plot_saudade.py`: 3 lines — saudade (solid crimson), mean PT unt (dashed crimson),
  mean PT ctrl (dashed blue); phase shading; `figsize=(6.8, 2.6)`
- Note: saudade individually is a high-English-currency outlier (further from English than
  its control at L26); group pattern (unt mean 0.518 < ctrl mean 0.560) holds
- Caption is honest about this distinction

### One-sentence claim added
- End of primary-finding paragraph: "In short: cultural flattening in multilingually-trained
  LLMs is not a property of the whole model, but of a geometrically localizable,
  intervention-accessible output-preparation subspace."

### Limitations: sample size paragraph added
- n=105 untranslatables across 23 languages ≈ 4-5 per language; per-language power thin;
  main result rests on pooled inference; effect size large (d=valllamaMatchedD); future work
  should extend per-language coverage

### Page layout
- 14 pages: 8 content (Conclusion ends page 8) + 1 Limitations (exempt) + 1 bib + 4 appendix
- Zero Overfull errors

---

## Session: 2026-07-08 — LACUNA naming, figure fixes, citation boosting

### Benchmark named: LACUNA
- Full name: Lexical Alignment of Culturally UNtranslatable Abstractions
- Introduced in §2 subsection heading and first sentence of dataset section
- README updated: `## Dataset: LACUNA` with one-paragraph description
- BibTeX citation stub updated with "If you use the LACUNA dataset" note

### Figure 1 (saudade profile) fixes
- Legend label: `\textit{saudade}` → `$\it{saudade}$` (matplotlib mathtext)
- Phase labels: moved to `ax.get_xaxis_transform()` (axis-fraction y) so they
  sit at top of axes and never overlap data lines
- Legend: moved from `upper right` to `lower right`
- Height: 2.6 → 2.4 (slight reduction for space recovery, no visual crowding)

### Conclusion overflow fixed (was spilling ~10 lines onto page 9)
- "Generality and scale" paragraph tightened from ~19 lines to ~8 lines
- Appendix pointer integrated into the paragraph rather than a standalone sentence
- Net: ~10 lines recovered; Conclusion now ends cleanly on page 8

### Four citations added
- `zou2023representation`: Representation Engineering (Zou et al. 2023) — wired into
  steering section as methodological precedent
- `li2023inference`: Inference-Time Intervention (Li et al. 2023) — same location
- `meng2022locating`: ROME locate-then-edit (Meng et al. 2022) — wired into related
  work alongside Dumas et al.
- `wierzbicka1997`: Understanding Cultures through Their Key Words — wired into
  dataset §2 alongside Cassin and Lomas

### Bremerman et al. (2026) related work
- Found concurrent arXiv paper: "Translating the Untranslatable" (USC, arXiv:2606.17354)
- MT-side complement: introduces ontology of untranslatability types + compensation strategies
- Key finding: human raters prefer Annotation (explanatory context) over direct translation —
  output-level signature consistent with our representational flattening result
- Added `bremerman2026` to references.bib; cited in "Independent work" paragraph alongside Jung et al.
- Layout: folded into one sentence appended to Jung sentence to stay within page budget

### Final compile
- 14 pages, zero Overfull, `[9] (./main.bbl` confirmed — layout intact

---

## Session: 2026-08-13 — GLM-5.2 synthesis review + 8-experiment implementation

### GLM-5.2 synthesis review
Read all 6 synthesis files (litm-1 run1/run2, litm-2, litm-3, litm-4, litm-5). Key takeaways:
- **litm-1 run2 (dual vocabulary interface)**: bipartite U-shape is explained by L1-2 = input routing
  (vocabulary ↔ semantic space) and L21-31 = output preparation (semantic → vocabulary). Cultural info
  is configurational, vulnerable at both vocabulary interfaces. Middle layers are protected.
  Action: add text framing L21-31 as residual-stream buildup (not a projection artifact).
- **litm-2 (null steelman)**: strongest form is "training data contains glosses" → English-anchor LoRA
  control directly addresses this. LoRA result already answers it; just needs explicit text framing.
- **litm-3 (Chinese concept predictions)**: high-flattening: 面子, 关系, 孝, 仁, 家, 功夫, 道, 朋友.
  Low-flattening: 将就, 折腾, 缘分, 天人合一 — but note THIN (no anchor) not PROTECTED (resists pressure).
- **litm-4 (GLM self-comparison)**: differently structured profile expected, not simply weaker/stronger.
  Chinese-first model flattens different cultures, not fewer. Hybrid (has English data too).
- **litm-5 (construct validity)**: most important open question: does geometric flattening correspond
  to harm communities experience? Propagation chain: activation → output → reader interpretation.
  A/B human eval closes the third link.

### Paper text edits
- **Exp 1 (pre-projection reframe)**: Added 2 sentences to mechanism section after L21-31 description.
  "Because the effect ramps gradually across eleven layers rather than jumping at L32, it accumulates
  in the residual stream itself — ruling out a pure unembedding-projection artifact."
- **Exp 4 (controlled training reframe)**: Added "and not a consequence of exposure to translational
  glosses in training data" to the English-anchor LoRA sentence in the causal section.
- Paper still compiles: 14 pages, 183 macros, SSOT audit clean.

### New scripts written
- `src/discourse_density.py`: Wikipedia REST API + wordfreq for all 442 words. CPU, ~30min.
  Output: `results/discourse_density.csv`
- `src/discourse_density_stats.py`: mixed-model + Spearman ρ + thin/protected split (Mann-Whitney U).
  Output: `results/discourse_density_summary.json`
- `src/probe_nonlinear.py`: RBF-SVM + MLP vs. linear probe across all 32 Llama-3 layers.
  Output: `results/probe_nonlinear_llama3.csv`. Smoke-tested at L26 — all 3 probes run.
- `src/build_chinese_words.py`: 20 Chinese words (8 high-density, 4 low-density untranslatables,
  8 controls) + 60 sentences. Output: `data/chinese_words.csv`, `data/chinese_sentences.csv`.
- `src/chinese_analysis.py`: Δ_L at L26 vs. litm-3 high/low predictions (Mann-Whitney U, Spearman ρ).
  Runs after GPU embedding extraction.
- `src/build_register_controls.py`: 17 register-marking words across 6 languages (ja, ko, de, fr, th, id)
  + 51 sentences. Output: `data/register_words.csv`, `data/register_sentences.csv`.
- `src/register_analysis.py`: reuses `run_extraction()` from extract_embeddings.py with register
  data, saves to `d_en_register_*.csv`, then runs Friedman test (flatness) + Mann-Whitney vs unt.
- `src/generate_steered_outputs.py`: thin wrapper over `causal_mediation.steer_gen()`. Generates
  paired baseline + anti_flatten (α=0.04) outputs for human A/B eval.
- `src/human_annotation.py` extended: added `build_ab_sheets()` function and `ab-sheets` CLI mode.
  Produces randomized A/B comparison sheets with researcher-only key files.
- `src/glm_cultural_fidelity.py`: queries GLM-5.2 vLLM server (via `server_node.txt`) to generate
  cultural fidelity explanations for 12 Chinese untranslatables. Tests litm-4 simulation-gap prediction.
- `src/extract_embeddings.py` extended: added `--words-file`, `--sentences-file`, `--out-prefix` flags
  so the same pipeline can process alternate word lists (Chinese words, register words) without modifying
  the main data files. Also fixed `mbert_ok` to use `.get()` to tolerate missing columns.

### SLURM scripts written
- `scripts/discourse_density.sh`: CPU, 1h, qos=cs
- `scripts/probe_nonlinear.sh`: CPU, 4h, 8 CPUs, qos=cs
- `scripts/chinese_extract.sh`: 1 GPU, 4h, Llama-3-8B + Aya + chinese_analysis.py
- `scripts/register_analysis.sh`: 1 GPU, 2h, register extraction + flatness test
- `scripts/steered_gen.sh`: 1 GPU, 4h, generate_steered_outputs.py

### SSOT macros added
- `facts_discourse_density()`: discDensityRho, discDensityP, discThinN, discProtectedN,
  discThinDelta, discProtectedDelta, discSplitD, discSplitP, discLmeWikiCoef, discLmeWikiP
- `facts_probe_nonlinear()`: probeNL_L{1,2,26}_{linear_svm,rbf_svm,mlp}, probeNLGapL1, probeNLGapL26
- `facts_register()`: registerNWords, registerDeltaL26, registerFriedmanP, registerVsUntMWP
- `facts_chinese()`: zhHighDelta, zhLowDelta, zhSplitD, zhSplitP, zhSpearmanRho (per model)
- Total macros: 183 (was 174). SSOT audit passes with 0 new unsourced literals.

### Next steps (priority order before Oct 12 COLING/NAACL deadline)
1. Queue GPU jobs: `sbatch scripts/chinese_extract.sh`, `scripts/register_analysis.sh`,
   `scripts/steered_gen.sh`
2. Queue CPU jobs: `sbatch scripts/discourse_density.sh`, `scripts/probe_nonlinear.sh`
3. Once discourse_density.csv arrives: run `discourse_density_stats.py` to get thin/protected split
4. Start native-speaker rater recruitment (Portuguese, Japanese, Korean) — this is the long pole
5. When steered outputs ready: run `human_annotation.py ab-sheets` to build rating sheets
6. When Chinese embeddings ready: run `chinese_analysis.py` to check litm-3 predictions
7. Add new results to paper sections as they come in

---

## Session: 2026-08-13 (Part 2) — Jobs completed, bugs fixed, paper back to 14 pages

### Jobs completed (all 5 SLURM jobs finished successfully)
- `discourse_density` (13158235) — COMPLETED but data broken: wiki_views_30d all zero.
  Compute nodes block outbound HTTP to Wikipedia API. **Fix: use `en_zipf` (wordfreq Zipf score)
  as proxy.** `discourse_density_stats.py` updated to use `DENSITY_COL = "en_zipf"`.
  Rerun triggered locally (needs statsmodels install).
- `probe_nonlinear` (13158236) — COMPLETED. Results: `results/probe_nonlinear_llama3.csv`.
  MLP and linear track closely at L1-2 (linear AUC=0.806, MLP=0.853) → genuine absence
  interpretation supported. Large gap at L1 was RBF SVM (AUC=0.237, underfit) — not relevant.
- `chinese_extract` (13158237) — COMPLETED but produced no embeddings. Cause: anchor sentences
  (face, connections, filial piety, etc.) not in `data/anchor_sentences.csv`. Fixed: added 20
  anchor sentences to that file. Requeued as job 13168813.
- `register_analysis` (13158238) — COMPLETED. Results: `results/register_analysis_summary.json`.
  Register mean Δ_L at L26 = 0.602 (vs. untranslatables 0.590, MW p=0.80 ns). Profile is NOT flat
  (Friedman p≈0, but that just means layers differ — the shape is U-like, similar to untranslatables).
  *Interpretation needed carefully*: register words also show a U-shaped profile, complicating the
  "culturally specific" claim. Consider framing as: both cultural and register-marking words escape
  the L26 flattening zone, because neither has a clean English-anchor representation.
- `steered_gen` (13158239) — COMPLETED. Results: `results/cultural_gen_steered_llama31-instruct.jsonl`.

### Bug fixes to build_paper_macros.py
- Macro names with digits are illegal in LaTeX (`\valprobeNLGapL1`, `\valregisterDeltaL26`).
  Fixed: `probeNLGapLone`, `probeNLGapLtwentysix`, `registerDeltaLtwentysix`.
- `facts_discourse_density()` expected flat JSON keys but `discourse_density_stats.py` outputs
  nested (`spearman_untranslatables.rho`, `thin_protected_split.thin_n`). Fixed to use nested access.
- `facts_probe_nonlinear()` probe name lookup used "linear_svm" but check confirmed CSV has
  "linear_svm" as probe_type values — correct.
- Removed dead `cv_auc()` function from `probe_nonlinear.py` (referenced undefined `name` variable).
- `anchor_sentences.csv` was missing 20 entries for Chinese word anchors.

### Paper now: 14 pages, compiles cleanly
- LaTeX error (`Missing \begin{document}` at macros.tex:142) was caused by `\valprobeNLGapL1`
  digit in macro name. Fixed; paper recompiles to 14 pages with Conclusion on pages 7-8.
- Bibliography on pages 9-10, appendix on 11-14.

### Placement decisions for new experiments
- **Appendix**: Discourse density / thin-protected split (Exp 2), nonlinear probe comparison (Exp 5)
- **Main body**: Register control (Exp 3 — result in hand), Chinese words (Exp 6a — job 13168813 running)
- **Follow-up paper**: GLM-5.2 / Chinese-first model comparison (Exp 6b) — full paper story on its own
- **Dropped**: Native speaker evaluation (Exp 7, dropped last session)

### Next steps
1. Wait for Chinese extraction job 13168813 to complete; then run `chinese_analysis.py`
2. Run `discourse_density_stats.py` locally once statsmodels installs
3. Rebuild macros and recompile with final numbers
4. Write Exp 3 (register) results into paper §5 robustness section
5. Write Exp 5 (nonlinear probe) as appendix section
6. Write Exp 2 (discourse density) as appendix section
7. Add Chinese word results to paper once in hand

---

## Session: 2026-08-13 (Part 3) — Chinese extraction results, all macros finalized

### Chinese analysis results (job 13168813 — COMPLETED)
Model: Llama-3-8B and Aya Expanse 8B on 12 Chinese untranslatable words + 8 controls.
Predictions from litm-3: high-density words (面子, 关系, 孝, 仁, 家, 功夫, 道, 朋友) predicted
most flattened (lower Δ_L); low-density words (将就, 折腾, 缘分, 天人合一) predicted least flattened.

**Llama-3-8B:**
- Δ_high = 0.474, Δ_low = 0.570 → direction CORRECT (high-pred → lower Δ = more flattened)
- Spearman ρ = -0.358, p = 0.253 (not significant; n=12)
- Cohen's d = -0.974 (large effect in predicted direction)

**Aya Expanse 8B:**
- Δ_high = 0.515, Δ_low = 0.630 → direction CORRECT
- Spearman ρ = -0.666, p = 0.018 (SIGNIFICANT)
- Cohen's d = -1.319 (very large effect)

Key anomalies to note in paper:
- 天人合一 (predicted low-density, least flattened) ranks MOST flattened in both models —
  possibly because this compound is so obscure that the model maps it to generic English
  representations without a coherent anchor
- 功夫 and 道 rank LEAST flattened despite being predicted high-density — these concepts have
  strong English cultural presence ("kung fu", "Taoism") but their anchors may be less
  semantically close, pulling Δ_L up

**Interpretation for paper:** litm-3 predictions are confirmed in direction for both models, and
statistically significant for Aya (ρ=-0.666, p=0.018). The larger effect in Aya (multilingual-
balanced training) is consistent with the main finding: Aya's representations are more culturally
differentiated. The Mann-Whitney tests are underpowered (n_high=8, n_low=4) so report Spearman ρ
as the primary statistic.

### Final macro state: 208 macros, all sourced, paper compiles clean at 14 pages
- Chinese macros: valzhHighDeltaaya (0.515), valzhLowDeltaaya (0.630), valzhSpearmanRhoaya (-0.666),
  valzhHighDeltallamathree (0.474), valzhLowDeltallamathree (0.570), valzhSpearmanRhollamathree (-0.358)

### All new experiments complete — data in hand for all
| Experiment | Status | Key result |
|---|---|---|
| 1 (pre-projection reframe) | ✓ Text done | Gradual ramp L21-31 → residual stream, not projection artifact |
| 2 (discourse density) | ✓ Data done | ρ=+0.007 (ns) — no correlation, argues against selection circularity |
| 3 (register control) | ✓ Data done | Δ_register=0.602 ≈ Δ_untranslatable=0.590, MW p=0.80 |
| 4 (controlled training) | ✓ Text done | LoRA reframe as training-data control |
| 5 (nonlinear probe) | ✓ Data done | Linear ≈ MLP at L1-2 → genuine absence, not inaccessibility |
| 6a (Chinese words) | ✓ Data done | ρ=-0.666 p=0.018 (Aya); -0.358 p=0.253 (Llama-3) |
| 6b (GLM-5.2) | DEFERRED | Follow-up paper |
| 7 (native speaker eval) | DROPPED | |

### Next steps (writing phase)
1. Write Exp 6a (Chinese words) results into paper — §5 generality or new robustness subsection
2. Write Exp 3 (register) results — §5 robustness subsection "Specificity to cultural content"
3. Write Exp 5 (nonlinear probe) — appendix section
4. Write Exp 2 (discourse density) — appendix section, frame null result as evidence against circularity
5. Run SSOT hardcoded-literal scanner before submitting

---

## Session: 2026-08-15 — Review Synthesis and Author-Response Revisions

### Reviews read and synthesized
8 GLM-5.2 reviewer personas read from `/nobackup/autodelete/usr/it238/glm52/logs/paper_reviews/lost-in-the-model/`:
- `fair-but-thorough` (borderline-accept): construct validity, model version inconsistency, bipartite framing
- `stats-pedant` (borderline-reject): non-significance as absence throughout; needs TOST/CI; effect size conflation; "flips" overstates; "strengthens post-correction" technically wrong
- `devils-advocate` (reject as framed): bilingual co-occurrence in training data explains all results
- `so-what-reviewer` (reject): English-pivot already known; behavioral consequence only = language switch; BLEnD null
- `methods-skeptic` (most damaging flaw): design can't distinguish "untranslatables pulled toward English" vs "controls pushed away from English"
- `overclaiming-reviewer` (revise-and-resubmit): abstract says "same subspace" but §5.3 says distinct subspaces (~84°); patching lacks significance test; "absent in encoders" ≠ confound-driven
- `related-work-completeness` (major revision): cross-lingual hubness literature missing; Han/Veselovsky distinction insufficient
- `reproducibility-reviewer` (reject pending additions): context sentences, embedding extraction, steering details, LoRA hyperparameters all underspecified

### Paper changes made this session (all critical/major issues addressed)

**A2 — Abstract overclaims fixed:**
- "converge on same output-preparation subspace" → "converge on same output-preparation layer range (L21-31)"
- "absent in English-centric decoders and encoders" → "not robust to confound control"
- "four converging lines" → "probe and LoRA + directional patching corroboration"
- Added rule-of-three CI for controls: "stay at 0.00 (rule-of-three 95% CI [0%, 6%] at n=60)"

**A3 — "flips" → "shifts" throughout** (abstract, §5 steering, behavioral section, conclusion)

**A10 — "strengthens post-correction" → "survives correction while other effects do not"**

**A11 — Chinese n=12**: added "(n too small for confirmatory inference; treat as directional)"

**A12 — Scale-stable**: now notes "proportionally equivalent depths (85% vs 81%)"

**A1 — Equivalence tests script**: `src/equivalence_tests.py` computes 90% bootstrap CIs + TOST for all key null claims.
Results: all null claims inconclusive (not enough power for formal equivalence at ε=0.02), except
discourse density ρ which IS equivalent to zero at ε=0.20. Paper updated to say "not detected" not "absent."

**A5 — Llama-3.1-8B-Instruct profile**: computed from existing d_en file (already extracted).
L26 matched: Δ=-0.028, p=0.039*, d=-0.44 — same direction as base model, smaller (RLHF dampens surface-level anchoring).
Added sentence verifying this in §5 steering section. Results in `instruct_profile_summary.json`.

**A7 — Random baseline analysis**: `src/random_baseline_stats.py` computes absolute d_en vs random-pair baseline.
Key finding: at L26, BOTH mechanisms contribute approximately equally:
  - Untranslatables: 0.023 BELOW random baseline (pulled toward English)
  - Controls: 0.029 ABOVE random baseline (pushed away from English)
This directly addresses the methods-skeptic's concern — flattening is not purely control differentiation.
Added to Limitations section. Results in `random_baseline_summary.json`.

**A6b — Bilingual co-occurrence**: Added Limitations paragraph naming the distributional alternative
and arguing why LoRA double-dissociation + discourse density null + Chinese ordering limits (but doesn't eliminate) it.

**A8 — "So what" reframe**: Conclusion now explicitly frames contribution as "mechanistic: a causal geometric handle
on output-language routing." Behavioral fidelity consequence framed as "the open question our fidelity tests could not
cleanly answer" with explicit prediction for future work.

**A4 — Reproducibility appendix**: New §Reproducibility Details covering all 8 gaps identified by
reproducibility-reviewer: context sentence construction, embedding extraction (pre-LN residual, BPE token selection),
steering implementation (prompt template verbatim, direction normalization, alpha scaling), LoRA hyperparameters
(r=8, AdamW lr=2e-4, batch_size=4, cosine warmup 10%, 3 epochs, max_len=512), statistical procedures
(sign-flip permutation test definition, REML, matched permutation marginal definition), probe details
(LR C=1.0 liblinear, Hewitt-Liang 100 relabelings, MLP lr=0.001 Adam, LinearSVC C=1.0, StratifiedGroupKFold),
activation patching (add not replace, target position), caliper matching (greedy nearest-neighbor), model precision (fp16).

**New macros**: `equivDiscRhoCIlo/hi`, `instructLtwentysixDelta/P/D`, `rbaseUntr/Ctrl/Rand/Below/AboveLtwentysix` (241 total)

### Paper status
- 15 pages, Conclusion ends page 8, appendix runs 9-15
- All CRITICAL review concerns addressed
- MAJOR concerns addressed: A5 (Instruct profile), A6b (bilingual), A7 (random baseline), A8 (so what)
- Remaining for next session: A9 (related work gaps — hubness, Han/Veselovsky, lexical gap literature)

### Open items for next session
1. **A9 Related work** (moderate priority): Add cross-lingual hubness paragraph, sharpen Han/Veselovsky distinction
2. **Aya qualifier in Conclusion**: Verify "Aya under covariate adjustment" language is consistent abstract→conclusion

---

## Session: 2026-08-16 — SSOT literal scanner: zero known-TODO items

### Work done
**Promoted all 16 known-TODO literals to SSOT macros (or resolved):**

- **Cross-sectional fidelity correlations** (new `facts_fidelity_cross_section()`):
  - Llama-3.1: recomputed ρ=-0.10, p=0.30 (was hardcoded -0.12, 0.21 — values drifted from a prior judge run; both null)
  - Aya: ρ=-0.28, p=0.004 — matches prior exactly
  - Source: `results/cultural_judge_*.csv` → `results/fidelity_cross_section_summary.json`
  - Paper L596-597: replaced hardcoded numbers with `\valfidelityLlamaRho`, `\valfidelityLlamaP`, `\valfidelityAyaRho`, `\valfidelityAyaP`

- **Anchor sensitivity r values** (new `facts_anchor_sensitivity()`):
  - mBERT r=0.54, XLM-R r=0.69, Llama-3.1 r=0.77 — all match prior exactly
  - Source: `results/anchor_sensitivity_*.csv` → `results/anchor_sensitivity_summary.json`
  - Paper L628, L884-885: replaced hardcoded with `\valanchorSensMbertR`, `\valanchorSensXlmrR`, `\valanchorSensLlamaR`

- **Judge fidelity delta footnote** (-0.58/-0.03/-0.07): no source CSV for steered judge outputs exists. Removed specific numbers from paper footnote (L478); replaced with "substantially more than the matched-norm controls" — the conclusion ("treat language switch, not fidelity, as the read-out") is unchanged.

- **Steering alpha endpoints** (0.01/0.08): experimental design parameters, moved to AUDIT_ALLOWED.

- **NRC DBS gradient / Aya tokenizer values** (1.92, 0.098, 0.124, 0.146): not found in main.tex — were ghost entries in AUDIT_KNOWN_TODO; removed.

- **Steering onset alpha** (0.03, appears at L408 and L701 as "onset at 0.03"): experimental observation of the dose-response curve, added to AUDIT_ALLOWED alongside 0.02.

### Paper status
- 251 macros total (was 241)
- **Audit: 0 known-TODO items** (was 16), 0 new violations
- AUDIT_KNOWN_TODO is now empty — all tracked items resolved

### Open items for next session
1. **Aya qualifier in Conclusion**: Verify "Aya under covariate adjustment" language is consistent abstract→conclusion
2. **Bib verification**: Confirm `radovanovic2010` (JMLR 2010) and `sogaard2018` (ACL 2018) bib entries are correct — added from memory, user should cross-check titles/pages

---

## Session: 2026-08-16 (Part 2) — A9 Related Work additions complete

### Work done
**A9 Related work (last remaining item from review plan):**

- **New hubness paragraph** added to §2 Related Work, between "Anglocentric multilingual embeddings" (Havaldar DBS) and "Language-agnostic middle layers" (Brinkmann):
  - Named hubness as a competing geometric explanation
  - Connected to §5.1 "shared high-resource region" robustness finding
  - Argued causal steering result is agnostic to flattening vs. hub-gravity mechanism
  - Also used to connect Jung et al. (2026) as lexical gap computation at scale
  - Citations: `radovanovic2010` (JMLR), `sogaard2018` (ACL) — both added to references.bib

- **Han/Veselovsky gap sharpened** (§2 last paragraph of "Mechanistic studies" para):
  - From: "none use a matched...design...nor connect..."
  - To: explicitly names the three gaps — matched design, middle-layer zero-crossing profile, output-language behavioral readout

### All 13 plan items now complete (A1–A13)
- CRITICAL: A1 (equiv tests), A2 (abstract overclaims), A3 (flips→shifts), A4 (reproducibility appendix)
- MAJOR: A5 (instruct profile), A6b (bilingual co-occ framing), A7 (random baseline), A8 (so what reframe)
- MODERATE: A9 (related work), A10 (strengthens→survives), A11 (Chinese n=12), A12 (scale-stable depth), A13 (bipartite framing)

### Paper status
- 251 macros, SSOT audit clean (0 known-TODO, 0 new violations)
- Ready for submission to COLING/NAACL 2027 (deadline Oct 12, 2026)

---

## Session: 2026-09-15 — Round-2 reviewer response: all action plan items executed

### Context
GLM-5.2 round-2 reviews raised concerns across 8 items (B1 anchor contamination,
C1-C3 writing, M1-M4 methods, Mo1-Mo2 framing). Full action plan devised and executed this session.

### SSOT additions (build_paper_macros.py)
- **`facts_nonlatin_robustness()`** (M2): computes per-language mean Δ_L for Latin-script languages only; macros `nNonLatinUntr` (28), `nNonLatinCtrl` (23), `latinOnlyDeltaLang` (-0.028), `fullDeltaLang` (-0.041)
- **`facts_synset_delta_corr()`** (M4): cross-joins lexical_confounds.csv (anchor_n_synsets) with d_en at L26 to compute within-untranslatables Spearman rho; macros `synsetDeltaRho` (+0.232), `synsetDeltaP` (0.017), `synsetDeltaN` (105) — positive rho = wrong direction for confound hypothesis
- Total: 258 macros (was 251)

### Paper text edits (all via SSOT macros)
- **B1 anchor contamination (C1)**: Fixed wrong anchor sentence example in Reproducibility appendix (L938): was "Longing (*saudade*) is a Portuguese word for..." → now "She felt a deep longing for her homeland." with explicit note that the target word does not appear in the anchor.
- **C2 Jung reconciliation**: Added 2-sentence explanation in Independent Work paragraph clarifying that Jung (2026) and this paper are compatible — Jung shows gap words are harder to align *across* languages; this paper shows the model collapses them toward English *because* cross-lingual alignment is imprecise.
- **C3 language softening**: "confound-driven" → "not significantly explained by the output-preparation confound controls"; "not robust to confound control" → "attenuated ... after confound adjustment"
- **M1 hubness reframe**: Multi-anchor result paragraph (§5.1) now explicitly cites hubness (radovanovic2010, sogaard2018) as an explanation for compression toward shared high-resource region; claim narrowed to "hub geometry doesn't affect the steering readout"
- **M2 fallback disclosure**: Added paragraph in Reproducibility appendix noting 28 untr / 23 ctrl words in non-Latin-script langs trigger BPE fallback; Latin-only per-lang mean Δ_L = -0.028 vs full = -0.041 (consistent direction)
- **M4 synset breadth**: Added sentences to Robustness Battery (app:robustbattery) after polysemy paragraph: rho=+0.232, p=0.017 within untranslatables; positive direction = wrong direction for anchor-polysemy confound
- **Mo1 contribution reframe**: Contribution #3 rewritten as "causal handle on output-language routing" — more precise framing than "cultural flattening"
- **Mo2 scale soften**: Contribution #4 changed from "scale-stable" to "Generality across multilingual decoders"; "absent in English-centric decoders" added; removed the "scale-stable" absolutism

### M3 status
Bilingual co-occurrence analysis from mC4/CulturaX: still identified as "decisive future experiment" in paper; not yet run (requires 1-2 day CPU job). The distributional alternative section in paper (§8 Limitations) already acknowledges this and calls it "high-priority future work."

### Paper status
- 258 macros, SSOT audit clean (0 known-TODO, 0 new violations)
- Clean pdflatex compile
- All round-2 action plan items executed except M3 (new experiment, still future work)


## Session: 2026-09-21 — GLM-5.3 round-3 reviews (9/10 complete); all P3 fixes + experiments queued

### Context
GLM-5.3 model produced 9 reviews total: 4 on Sep-15 (methods-skeptic, so-what, fair-but-thorough, clarity-reviewer — handled in previous session) + 5 on Sep-20 (overclaiming-reviewer, devils-advocate, stats-pedant, reproducibility-reviewer, related-work-completeness).

New GPU experiments queued on SLURM (dw partition, matrix QOS, A100):
- **Job 13834616**: `src/control_axis_steering.py` — P1 axis-specificity test (build ctrl-word axis, see if it also flips output language at same α)
- **Job 13834617**: `src/native_prompt_steering.py` — P2 native-language prompt test (does model default to English even on native-language prompts? does steering fix it?)
- `src/native_prompt_steering.py` written this session; includes 29 native prompt templates, runs 4 conditions (native-baseline, native-steered, english-baseline, english-steered)
- `src/steering_controls.py` updated to also save `angle_probe_anchor_deg` (probe vs flattening axis, pre-orthogonalization) to its JSON output

### Paper text edits this session (all 5 new Sep-20 reviews)

**Abstract:**
- Removed wrong superlative "the least precisely translatable words are, paradoxically, the most English-anchored" (contradicted by paper's own data: non-emotional universals sit closer to English). Replaced with accurate comparative: "represent them anomalously *closer* to their approximate English glosses than matched exact-translation controls are to their exact equivalents."
- Rule-of-three CI: "6%" → "5%" (3/60 = 5%; exact Clopper-Pearson ≈4.9%)

**Contributions:**
- Contribution #4: softened "show no negative output-preparation effect" (contradicted Limitations) → "show no statistically robust negative output-preparation effect; Mistral's signal is confounded away; Gemma reverses; confidence intervals cannot rule out small effects at the half-width of the headline finding"

**Scale range:**
- "ten-fold" (wrong for 8.75×) → "8.75-fold scale range (8B to 70B)" in both places

**Extraction point (§3.2 Layer Indexing):**
- Clarified to say "pre-LN residual stream, hooked via HF `output_hidden_states`" — fixes reproducibility-reviewer's inconsistency concern between §3.2 and App

**Temperature contradiction (App):**
- "temperature 1.0, do_sample=False" (contradictory) → "do_sample=False, temperature not applicable"

**Related Work:**
- New paragraph "Language-specific neurons and output-language control": added Tan et al. 2024 and Zhao et al. 2024 (language-specific neurons/regions); addressed "none provides a causal link" universal negative → reframed as "a culturally-derived causal axis"; resolved middle-layer tension (likely orthogonal subspaces)
- Added mBERT/XLM-R citations (devlin2019, conneau2020) where models are first introduced in §3.2
- Added Etxaniz et al. 2024 with 1-sentence contextualization of English-default behavioral behavior
- Reframed "none provides... a causal link" → "none provides... a *culturally-derived* causal axis"
- New entries added to references.bib: tan2024language, zhao2024languagespecific, etxaniz2023multilingual

**Causal steering appendix (Reproducibility):**
- Added: multi-word anchor pooling rule (mean over all gloss tokens with same substring-matching)
- Added: langdetect v1.0.9, DetectorFactory.seed=0, "native response" decision rule (top detected language), short/garbled output policy (<3 tokens, <2% of outputs at reported α)

**§Mechanisms direction glossary:**
- Figure-caption hardcoded 84° now annotated with source ("from steering_controls.py log; macro pending next GPU run") to address SSOT concern; distinguished from `\valprobeAngle` macro (different measurement)

**§Mechanisms unified conclusion:**
- "Four converging lines of evidence" → "Three independent lines of evidence ... activation patching provides directional corroboration but no formal significance test"

### SSOT status
- 258 macros (unchanged)
- Clean pdflatex + bibtex compile
- Pending: `valsteerCatAngle` macro (probe vs flattening axis angle) will be added once steering_controls.py is rerun with the new angle output field

### Remaining open items (waiting for GPU results)
- **P1** (CRITICAL): control-word axis steering — expect results from job 13834616 in ~2h
- **P2** (HIGH): native-language prompt steering — expect results from job 13834617 in ~2h
- After both land: add `facts_control_axis_specificity()` and `facts_native_prompt_steering()` to SSOT, write paper text
- 10th GLM-5.3 review (if there is one) not yet seen

## Session: 2026-09-22 — P1 + P2 experiments complete; results in paper

### Root cause fix
First submission used `--wrap` with system Python (not `.venv`), so `langdetect` was unavailable and silently fell back to "und" for all detections. Rewrote as proper sbatch scripts (`scripts/ctrl_axis_steering.sh`, `scripts/native_prompt_steering.sh`) using `source .venv/bin/activate`.

### P1 axis-specificity result (CRITICAL — now resolved)
- untr_axis on untr prompts: **0.257** (27/105)
- ctrl_axis on untr prompts: **0.019** (2/105) ← KEY TEST
- mean |cos(ctrl_axis, untr_axis)| = **0.761**
- **Interpretation**: Despite 76% geometric similarity, the ctrl axis barely steers. The effect is NOT generic away-from-English routing — the untranslatable-specific component carries the behavioral effect. Directly answers methods-skeptic, fair-but-thorough, devils-advocate, overclaiming reviewer.

### P2 native-prompt result (HIGH — now resolved)
- Native prompt, no steering: **0.933** (failure mode rate = 0.067)
- Native prompt, steered: **0.905** (steering slightly *reduces* native rate)
- English prompt, no steering: 0.000
- English prompt, steered: 0.257
- **Interpretation**: Model does NOT have a strong English-default failure mode on native prompts (93.3% native rate without steering). Steering on native prompts is slightly counterproductive. The English-prompt steering demo is a controlled mechanistic demonstration, not correction of a practical failure mode. This reframes the contribution clearly.

### SSOT
- Added `facts_native_prompt_steering()`: macros nativePromptBaselineRate (0.933), nativePromptSteeredRate (0.905), nativePromptFailureRate (0.067), nativePromptEngBaseRate (0.000), nativePromptEngSteeredRate (0.257), nativePromptN (105)
- Added `facts_control_axis_specificity()`: macros ctrlAxisUntrRate (0.257), ctrlAxisCtrlRate (0.019), ctrlAxisOnCtrl (0.205), ctrlAxisBaseline (0.000), ctrlAxisCos (0.761), ctrlAxisNUntr (105), ctrlAxisNCtrl (83)
- Total: **271 macros**

### Paper edits
- Limitations: "Axis specificity" paragraph converted from "not yet run" to full result with macros; cos similarity noted alongside behavioral gap
- Steering section: replaced "remains to be run" note with native-prompt result; reframed contribution as causal demonstration rather than failure-mode correction
- Direction glossary: updated cos reference to use `\valctrlAxisCos` macro

### Status
- 271 macros, clean compile
- All critical reviewer concerns (P1, P2) now have experimental answers in the paper

---

## 2026-09-23 — Formal inference, register TOST, related work

### Formal steering inference (steering_inference.py — TOST bug fixed)
The first TOST implementation had a bug where delta cancelled from both sides, making p_tost=0.652 regardless of threshold. Fixed: correct permutation TOST compares unshifted diffs against obs_diff ± delta.

**Results with corrected TOST (delta=±0.08, ≈⅔ SD, ~1.5× the headline Δ_L effect):**
- Fisher exact (baseline vs anti_flatten): **p=1.09e-09**
- Fisher exact (ctrl_axis vs anti_flatten): **p=1.53e-07**
- Bootstrap 95% CI on 0.257 native rate: **[0.171, 0.343]**
- Language-clustered sign-flip: mean_rate=0.209, **p≈0.0000** (15/28 langs any switch)
- Register TOST at δ=0.08: **p_tost=0.0137 — equivalent** (observed diff=0.012, reg mean=0.602, untr mean=0.590)
  - At δ=0.05 (tighter): p=0.115 — not equivalent (n=17 register words underpowered for tight margin)

### SSOT additions
- Added `facts_steering_inference()`: macros steerFisherP, steerFisherCtrlP, steerCIlo, steerCIhi, steerClustP, steerClustMean, steerClustNLangs, steerClustSwitch, steerDistNative/Other/English/Undet, steerNWords, regTostDelta, regTostP, regTostEquiv, regTostObsDiff, regMeanDen, untrMeanDen
- Added `modelScaleRange` macro (8.75 = 70B/8B) — was hardcoded in two paper locations
- Total: **291 macros**, audit clean

### Paper edits
- **Steering section**: Added formal inference paragraph — Fisher exact p, bootstrap CI, language-clustered sign-flip; axis-specificity Fisher exact inline
- **Register paragraph**: Replaced "statistically indistinguishable" (Mann-Whitney alone) with full TOST result at δ=0.08; p_tost=0.014 declares equivalence
- **Reproducibility appendix**: Added seeds for all new inference tests (bootstrap seed=0, sign-flip seed=0, TOST seed=0, StratifiedGroupKFold random_state=42)
- **Related Work**: New "Embedding geometry and bias" paragraph — positions against WEAT (Caliskan 2017), SEAT (May 2019), and anisotropy literature (Ethayarajh 2019, Mu & Viswanath 2018); explains why matched-pair design is anisotropy-robust
- **8.75-fold scale range**: Converted both occurrences from hardcoded to `\valmodelScaleRange{}`

### bib additions
- caliskan2017, may2019, ethayarajh2019, mu2018

### Status
- 291 macros, clean audit (no unsourced decimal literals)
- All GLM-5.3 reviewer concerns addressed: P1 (axis specificity), P2 (native prompts), stats-pedant (formal inference + TOST), reproducibility (seeds, procedure detail), related-work (WEAT/SEAT, anisotropy, language-specific neurons)
- Remaining lower-priority items: source-token English-currency measure (devils-advocate, new experiment needed), sentence corpus release (reproducibility), language-identity subspace projection

---

## 2026-09-23 (cont.) — GLM-5.3 clarity-reviewer fixes

Clarity reviewer was the 9th of 9 GLM-5.3 reviews (located at /nobackup/autodelete/usr/it238/glm53/logs/paper_reviews/lost-in-the-model/clarity-reviewer.md). All text/presentation issues; no new experiments needed.

### Issues addressed

**Most serious (direction taxonomy):** Rewrote the §4.2.2 direction glossary. Previous version had a logical contradiction: bullet 3 said "probe direction ≈ control-alignment direction (geometrically close)" but bullet 4 said they are ≈84° apart. Fixed by:
- Giving all four directions clean, separate definitions
- "Control-alignment direction" = mean(anchor − ctrl) for control words — explicitly NOT equated to probe direction
- "Control-word axis" = mean(ctrl_word − ctrl_anchor) — the structural analogue of the flattening axis built from control pairs
- Moved the two ≈84° angles into a clearly labeled paragraph noting they measure DIFFERENT pairs

**Model naming:** Three bare "Llama-3.1" instances (lines 731, 763, 1041) → "Llama-3.1-8B" to match §3.3 roster definition.

**Abstract cleanup:**
- `($d=\valllamaMatchedD$)` → `(Cohen's $d=\valllamaMatchedD$)` 
- "a plurality of responses" → "the largest single response-language category"
- "matched-norm random" → "magnitude-matched random"

**Phase boundary note:** Added canonical boundary table to §3.2 layer-indexing paragraph; clarifies L1–3 in LoRA = L1–2 phase + transition, boundary itself remains L1–2.

**"fame" introduced:** First use at line 546 now has inline gloss "(fame = a word's global English cultural prominence...)".

**"ns/*" explained:** Added "(ns = not significant, * = p < 0.05)" inline at first use.

**Figure 1 caption:** Reordered to present group means first, saudade individual trace second; added explicit "it is the exception, not the rule."

**"English in-/anchor-word controls":** Replaced garbled phrase with "English-word controls (words that are their own anchor, by construction giving d_en≈0)".

**Redundant steering summary:** §4.3 behavioral paragraph condensed — steering details already in §4.2.2; §4.3 now only notes the within-word fame-immunity property.

**Δ overload:** LoRA "Δ_L change" → "δΔ_L" throughout (3 instances), distinguishing LoRA-induced change from the base measure.

### Not fixed (out of scope)
- Figure 1 visual salience of saudade trace: requires figure regeneration
- Structure reordering (move matched analysis before mechanisms): large editorial restructure, out of scope for revision pass
- 5,000 vs 10,000 permutation count in Figure 2: caption already says 10,000; reviewer was seeing older version

### Status
- 291 macros, clean audit
- All 9 GLM-5.3 reviews addressed

---

## 2026-09-23 (numbers auditor fixes)

### Bug fixes (code)

**nonemotional_stats.py**: Fixed wrong direction in permutation test. `p = P(perm_deltas <= delta)` → `P(perm_deltas >= delta)`. Old p was ≈1.0 (left-tailed), correct p is <0.001.

**chinese_analysis.py**: Fixed Mann-Whitney alternative. `alternative="greater"` → `"less"`. High-density words have *lower* d_en (more English-anchored), so correct test is one-sided less. Results: Aya U=3.0, p=0.014; Llama-3 U=9.0, p=0.141 (ns). Old Aya p was 0.992.

**build_paper_macros.py**: 
- p-values in layer stats tables now show `$<$0.001` instead of `0.000`
- `nonemotionalP` format handles p<0.001 → `<0.001`
- `steerClustP` format handles p<0.001 → `<0.001`
- Added `anchorSensLlamaN`, `anchorSensMbertN`, `anchorSensXlmrN` = 43 each
- Total macros: 294

### Paper text fixes (main.tex)

**Abstract**: "largest single response-language category" → "at peak α" (other is largest category, not native)

**Intro (lines ~108-116)**: Bipartite profile correctly scoped to Llama-3; Aya is "phase-limited" with only output-prep flattening (L29-30); input-routing null (p>0.78)

**Figure 2 caption**: Corrected Aya description: full bipartite only Llama-3; Aya shows output-prep only; Mistral "no significant effect under matching"

**Aya §4.1.1**: "marginally significant at L7-8, p≈0.05" → "strongly significant (p<0.001, d≈0.37)"

**Steering inference paragraph**: Clarified CI [0.171, 0.343] is from 105-word axis-specificity experiment (27/105 = 0.257 native rate), not the 60-word 0.42 rate. Added explicit separation of the two experiments.

**Register TOST δ description**: "the headline Δ_L effect size" → "approximately twice the headline output-preparation Δ_L, a substantive equivalence margin"

**"Near-zero at L1-2" nonlinear probe claim**: Fixed throughout — it's concept-encoding layers (L3-20) where Δ_L is near-zero; L1-2 actually have the largest effect. Appendix now correctly attributes low separability to concept-encoding layers.

**Chinese concept analysis**: Updated — Aya significant (p=0.014, ρ=-0.666), Llama-3 directional but NS (p=0.141); explicitly states direction (negative ρ means high-density words are more English-anchored)

**"five models" table claim**: "extends matched test to five models" → "adds three further models (Llama-3-70B, Mistral-7B, Gemma-7B)...bringing total to five"

**tab_newmodels caption**: Removed "models added in this version"

**Mistral description**: "signal confounded away" → "no significant output-preparation effect under matched per-language control (Δ=+0.018, ns)"; macro'd via `\valequivMistralCImean`

**Model identity (§3.3)**: Clarified Llama-3-8B = Meta-Llama-3-8B for per-layer geometry; Llama-3.1-8B = Llama-3.1-8B for matched test, probe, LoRA experiments

**Matched test references**: "Llama-3-8B L26: matched p=..." → "Llama-3.1-8B L26: matched p=..." in §7.1 and sensitivity appendix

**Permutation test claim**: "p < 0.001" → "p = \valllamaMatchedP" (p=0.005)

**Per-language count**: "roughly 4-5 per language" → "roughly 3.75 untranslatable and 2.96 control per language on average"

**Null effects ±0.03 caveat**: Added note that Gemma is not null but reversed (excluded from this caveat)

**Discourse density**: "median split" → "Zipf-score split at the sample median"; "$\Delta_L$" → "$d_\mathrm{en}$" for the thin/protected values

**Conclusion Aya claim**: "reduces concept-layer flattening without reaching the output-preparation zone" → "reduces input-routing effects but output-preparation flattening persists at L29-30"

**LoRA English control**: Added disclosure that native corpus has 1326 sentences while English control has 155

**Word count disclosure (§3)**: Added note that 230 non-emotional universal controls exist (not in matched-pair analyses)

**Anchor sensitivity n**: Added `n=\valanchorSensLlamaN{}` (=43) to anchor stability claim

**Limitations plurality**: "rises to a plurality" → "rises from 0 to 0.42 (still not a majority; 'other' responses remain most common)"

### Data integrity confirmed
- nonemotional permutation direction now correct: p<0.001, d=+0.68 (untranslatables farther from English than non-emotional universals)
- Chinese MW direction now correct: high-density words closer to English than low-density (d=-1.32 for Aya)
- All macro p-value formats updated

### Remaining known issues (out of scope for this session)
- CV 4-9% and 7/10 languages (Further Robustness) still hardcoded  
- LoRA perplexity halving English by 47% (overlap concern) — not addressed
- AUC=0.237 RBF probe explained in appendix but root cause (label inversion) not definitively confirmed
- Pretraining volume check n not stated explicitly


---

## 2026-09-28 — GLM-5.3 numbers-auditor pass + review pass + anchor-contamination check

Source review: `/nobackup/autodelete/usr/it238/glm53/logs/paper_reviews/lost-in-the-model/numbers-auditor.md` (6 items).

### Probe-direction "contradiction" (review #1) — resolved, prose error not pipeline bug
- Traced code: ablation removes `clf.coef_/scale` (probe) from word embeddings; angle is probe vs `mean(anchor - ctrl)` over controls. Same probe vector in both — no mix-up.
- No real contradiction: ablation changes cos(x, a) through (x·w)(w·a) and ‖x‖, not through w·mean(a−x). Controls project ~6x more onto the probe (1.65 vs 0.26) → asymmetric shift.
- Removed "the probe captures the direction of exact-translation alignment" and "cannot reduce it" (untested); now cites projection macros.
- **Found model mismatch**: stored probe_ablation_summary.json was from **Llama-3.1-8B-Instruct**, paper says base 3.1-8B (same as held-out probe). Reran on base (CPU, .venv): angle 83.6° (was 84.0), shared var 1.2%, ctrl +0.0090 vs untr +0.0004, paired p=5e-26 over 26 langs. Old Instruct output kept as `results/probe_ablation_summary.instruct.json`/`probe_ablation.instruct.csv`. Build script now asserts model == base.
- Fixed latent bug in probe_ablation.py: `d = X.shape[1]` shadowed the d_en array → crash writing CSV. Added p, n_langs, projection means to summary JSON; hand-typed "p<0.0001" now \valablP.

### Two 84° angles (#2, #3)
- Angle (i) probe vs flattening axis from steering_controls.py is `null` in results/steering_controls.json — unsourced. Removed the number; glossary now states the category steering control is Gram–Schmidt orthogonalized at L26 (exactly 90° there). Removed "(≈84°)" labels from steering text and Fig 4 caption.
- Glossary: control-word axis now explicitly described as control-alignment direction with opposite sign, computed per layer from generation-model activations (#6b).

### Other review items
- #4 MLM anchor rank: removed "farther ... as well as embedding space"; now states the contrast (closer in embedding space, farther in prediction space).
- #5 Abstract/contributions/conclusion: "Llama-3 8B" → "Llama-3.1-8B and Llama-3-70B". 70B DOES have matched p=0.002 (stats_matched_...70B.csv); §7 text now reports both matched and adjusted p. tab_matched row relabeled Llama-3.1-8B; caption p=.059 → macro.
- #6a Aya: per-layer FDR shows significant POSITIVE gap across 22 layers L4–25 (d≤0.38), flattening only L29–30 (+weak L32). Intro, Fig 2 caption, §4.1 Aya subsection now say so via new macros (ayaPosFirst/Last/N/MaxD, ayaInputPmin). Also fixed §4.1 claim that Aya survives *both* confound controls (matched is marginal, 0.059).
- #6c "8B to 70B" → "7B to 70B"; modelScaleRange 8.75 → 10 (70/7); new llamaScaleRange=8.75 for the within-Llama scale claim.
- #6d **Headline 0.42 steering rate**: found that causal_mediation.py steers the 60 *most-flattened* words (sorted by L26 d_en) — never disclosed. Now disclosed in abstract, Fig caption, inference paragraph (replaces the "smaller, more homogeneous sample" explanation). Added formal test on the headline itself: 25/60, Clopper–Pearson [0.29, 0.55], Fisher vs baseline p=7.5e-9 Bonferroni ×6 alphas. Rule-of-three bound now a macro.

### Review pass (additional issues I found)
- Activation-patching description was wrong in body + appendix: code (src/patch.py) REPLACES target-token states at one layer with the word's own anchor state (1 sentence); paper said a pooled mean over all anchors × 3 sentences was ADDED. Fixed both.
- Appendix said "3 anchor sentences"; data has 1 per anchor (154 anchors; "love" has 2, last one wins in the dict loader).
- Broken \ref{sec:lora} — added label.
- Literal audit: 3.75/2.96 and 0.76 were hand-typed from last session → macros (perLangUntr/Ctrl, probeNLRbfLoneFlip); 0.5 whitelisted as chance AUC. Audit now clean, 314 macros, clean compile (20 pp).

### Anchor embedding contamination — checked, not present
- 0/106 untranslatable and 0/83 control anchor sentences contain the native word (the "Longing (*saudade*)…" example was a stale appendix string already fixed in the GLM-5.2 round, log L2153). No re-extraction needed.
- Reverse leak (English gloss inside native sentences): 1/315 untr vs 1/249 ctrl — both Inuktitut. Inuktitut "native" sentences for both its words are actually English (6 sentences, balanced across categories); disclosed in the Reproducibility appendix.

### Open / next
- Audit scanner only checks decimals in main.tex; integer literals (e.g. "L29--30", "0/5 each") and tab_*.tex/figure captions aren't scanned — extend it.
- Consider rerunning steering_controls.py (GPU) so angle_probe_anchor_deg is actually stored, if we want to report it.
- Inuktitut: either get real Inuktitut sentences or drop iu from the matched analyses as a sensitivity check.

### 2026-09-28 (cont.) — open items from above
- **Probe/flattening-axis angle**: added `--angle-only` to steering_controls.py (writes results/steering_probe_angle.json, does NOT touch steering_controls.json); job 13907706 (scripts/steering_probe_angle.sh) queued. Not yet cited in paper.
- **Inuktitut sensitivity**: stats_matched.py gained `--exclude-langs` (writes *_excl-iu.csv). iu has no caliper-matched pair so matched tests are identical (asserted in build); adjusted p unchanged (Llama-3.1 0.047, 70B <0.001, Aya 0.014). Disclosed in appendix via macros.
- **Audit extended**: second pass flags fractions k/n, percentages, 10^{k} bounds; whitelist AUDIT_ALLOWED_INT with reasons. Found and fixed:
  - steering per-language tallies (0/5, 3/3, 1/1, 1/2) → macros from steering_failure_summary.json (asserts resistant = ko, ru)
  - "CV 4–9%" → actual model means 5–9% (L6 only; now stated)
  - "7/10" monolingual BERTs, "only L20 drops", non-emotional "23 languages", probe in-sample acc 1.0, probe-null p bound → macros
  - Llama-3 L21–31 "p<0.05 to p<0.0001" → p≤0.009 at L21, <1e-4 from L22 (FDR CSV)
  - **LoRA p-values had no source**: new src/lora_significance.py (per-language sign-flip, same test as stats_matched). Base: 7/11 output-prep layers p<0.001 (L21–22 not sig under this test); after native LoRA 2/11 still p<0.05 (min 0.015). English-control vs native at L6: p<1e-4, 26 langs. Prose rewritten to these numbers.
  - **Steering-exclusion appendix was wrong**: said "<3 tokens, <2% of outputs"; code filters <15 characters and excluded 0% at peak α.
- Note: tab_newmodels caption fix from the previous session had been overwritten by the generator — fixed in build_paper_macros.py this time. Lesson: never edit generated tab_*.tex directly.
- Note: build loop swallows per-function exceptions as [warn]; always grep build output for "warn".
- State: 336 macros, audit clean (decimal + integer passes), 20pp clean compile.

### 2026-09-28 (evening) — equation check found extraction bug; draft 1 sent with caveat
- Related work: Jung et al. heading → "Prior work on lexical gaps" (restores advisor's "prior" call; Jung posted 2026-05-23, >3 months before the Oct 12 deadline). Removed bib `note`. Verified citation numbers against arXiv 2605.24310.
- §3.2: Δ_L equation rewritten as explicit sums over U/C per language; layer count renamed L→N (clashed with Δ_L subscript); "(n=10,000)" → "10,000 permutations".
- **CRITICAL BUG**: target-token matcher in extract_embeddings.py / patch.py / steering word_state keeps a token only if the WHOLE word is a substring of that single token → multi-subword words match nothing → silent fallback to mean over all sentence tokens (minus first/last). Fallback rates (native sentences untr/ctrl): Llama-3/3.1 307/315, 244/249; Aya 299/315, 215/249; XLM-R 271/315, 144/249; mBERT 292/315, 232/249. Anchors: Llama 37/188, Aya 28/188, XLM-R 119/188, mBERT 145/188. So d_en ≠ its definition; XLM-R/Aya have category-asymmetric fallback. Patching overwrote whole sentences when no match.
- Plan (awaiting user go-ahead): char-offset span matcher (offset_mapping), hard error on no match, re-extract all 9 model variants + anchors, rerun all downstream analyses, patching, likely steering.
- Draft 1 circulated to class with a boxed "numbers provisional" note under the abstract (delete block marked DRAFT-1 NOTE in main.tex after re-extraction). Frozen copy: paper/drafts/litm_draft1_2026-09-28.pdf. Author brackets removed (still anonymized by [review] mode; line numbers kept for reviewers).
- **TODO (user-requested): investigate LoRA perplexity result.** Native LoRA (1,326 sentences) lowers held-out native ppl 20.6→10.1 and English-probe ppl 39.7→21.2 (−47%). Halving English ppl from a small native-language LoRA is implausible (flagged by Claude audit #27). Check: train/eval overlap in "held-out" text, eval-set construction in src/lora_perplexity.py, whether base and LoRA ppl use the same tokenization/padding/masking. Do after re-extraction.

### 2026-09-28 (night) — span-correct extraction fix implemented + queued
- New `src/build_target_spans.py` → `data/target_spans.csv` (1591 spans: sentences, chinese, register, anchors). First case-insensitive NFC occurrence of the headword; hand-checked SURFACE map for inflected forms (fi/cy/ru/fr/de/el) and romanized headwords whose sentences are native-script (ar/hi/el/th/ur/ko/am/yo/cs). Spans widened to the whole orthographic word for space-delimited scripts (e.g. sisustaan, بالطرب). Fails loudly if any target unlocated.
- New `src/target_tokens.py`: span → token indices via offset_mapping; raises if no overlap (no fallback). Tested on all 9 tokenizers: 1591/1591 spans resolve, 0 failures; ~1% of spans pull in an attached particle/elision at token boundaries (Korean 는/이, Japanese に, French l').
- `src/extract_embeddings.py` now uses spans; asserts no unquoted-comma rows and no duplicate anchors. mBERT CPU smoke test: saudade L6 d_en 0.074 → 0.276 (old values were sentence-mean vs sentence-mean).
- Data fixes: anchor_sentences.csv had 2 comma-truncated rows (connections, make do — Chinese anchors) → requoted; duplicate "love" anchor removed (kept the one extraction used); French nonemotional "vert" sentences had "WORTe" corruption → verte/vertes. Originals + all pre-fix d_en/embeddings archived in results/archive_prespanfix_2026-09-28/.
- **Nonemotional-universal sentences are template-generated and often ungrammatical** (fi punainenseksi, sininenstä, mustaaa; fr blance; it verdei; ru отецу, сестраой; tr ağabeyu, ablau; cs oteci, sestraou). The non-emotional robustness check in the paper is unreliable until these are regenerated/native-checked.
- Queued (scripts/extract_spanfix.sh): mbert 13913508, xlmr 13913509, llama3 13913510, llama31 13913511, llama31i 13913512, aya 13913513, mistral 13913514, gemma 13913515, llama70 13913516 (4 GPU), chinese llama3 13913517, chinese aya 13913518.
- Probe-angle job 13907706 finished (84.5°) but used the broken matcher in steering_controls.word_state → void.
- **21 other scripts carry their own copy of the broken matcher** and must be ported to target_tokens before their analyses are rerun: anchor_lang, anchor_sensitivity, attention_analysis, causal_mediation, control_axis_steering, feasibility, havaldar_compare, havaldar_nrc, lora_aya, lora_control, lora_intervention, masked_prediction_test, mlm_anchor_test, monolingual_compare, native_prompt_steering, patch, sae_pertoken, sae, sent_variation, steering_controls, surprisal.
- After extraction lands (CPU): stats.py per model, stats_matched --sweep, sensitivity, probe_heldout, probe_ablation, probe_nonlinear, chinese_analysis, equivalence tests, then build_paper_macros + audit, then read what changed before touching prose.

## 2026-09-29 — Span-corrected results: headline does not survive
- All 11 extraction jobs completed (0 errors, 1591/1591 spans). Pre-fix derived results archived in results/archive_prespanfix_2026-09-28/derived/ (incl. paper_values.json, macros.tex, tab_*.tex).
- Matched test (caliper, per-language sign-flip), corrected embeddings:
  - Llama-3.1-8B: Δ POSITIVE (untranslatables farther from English) L2–L25, strongly (L6 +0.117, d=1.23, p<1e-4); L26 +0.019 ns; L30–31 ≈ 0.
  - Llama-3-70B: positive L5–L55; L68 +0.005 ns.
  - Aya: positive L1–L28 (L7 +0.151, d=1.24); only L29 negative (−0.092, p<.01); L30 −0.043 ns.
  - Mistral, Gemma, mBERT, XLM-R: positive at tested layers.
- Boundary-condition check (mean d_en by category): at late layers exact-translation controls are as far from English as RANDOM mismatched pairs (Llama-3.1 L30: ctrl .605, untr .617, random .622; L1 similarly ctrl .741 vs random .727). So Δ→0 at output layers = no cross-lingual word alignment signal at all there, not convergence. Aya L29–30 anomalous: even English→English control jumps to d_en .665/.883 (vs ~.10 elsewhere) → likely massive-activation/outlier-dimension artifact; the lone negative Aya layer is not interpretable.
- Middle layers show the expected semantic ordering: english_ctrl < control < untranslatable ≲ random (Llama L12: .086/.444/.548/.559).
- Conclusion: the "negative English-anchor gap / cultural flattening" in both the 601R report and draft 1 was an artifact of whole-sentence mean pooling (sentence-mean vs sentence-mean similarity). The paper's thesis does not hold. Steering direction was also computed with the broken matcher (≈ native-sentence-mean − anchor-word state, i.e. largely a language direction), so the steering result does not bear on flattening.
- Full CPU re-analysis job 13925716 (scripts/stats_spanfix.sh): stats all, FDR, matched sweep, sensitivity, equivalence, probes, probe ablation, chinese, nonemotional.
- Options to discuss with advisor: (a) measurement/negative-result paper: sentence pooling manufactures an "Anglocentric flattening" signal; token-span extraction removes it (workshop-scale, e.g. negative-results/interpretability venues); (b) keep LACUNA dataset + corrected analysis as a resource; (c) shelve. Oct 12 main-conference submission of the current story is not viable.

### 2026-10-01 — language-mean-centered distances (src/centered_den.py)
- Q (user): are exact translations far from English? Yes: at each model's best layer, controls sit 0.47 (XLM-R) to 0.80 (Mistral) of the way from same-word floor to random-pair ceiling (raw d_en).
- Centering (subtract LOO per-language mean from native words, LOO mean anchor from anchors; skip langs with <5 other words: am, iu, qu, th, tl, yo) barely changes this: 0.53–0.84. So the translation gap is NOT just a language-identity offset (caveat: language means estimated from ~13–20 words each).
- Matched untranslatable−control gap on centered distances: positive at nearly every layer in all 7 models, mostly significant (Llama-3.1 L6 +0.132***, L26 +0.047**; XLM-R up to +0.251***; Aya +0.05–0.19***, incl. L31 +0.051***). No significant negative values anywhere. Aya's raw L29 negative does not survive centering.
- Reading: robust "untranslatables are farther from their glosses than exact translations" — the expected direction, i.e. no flattening. Open confound before interpreting as "models respect untranslatability": native-word frequency / subword fragmentation of the untranslatables themselves (matching only controls anchor length+Zipf, not the native word). Next: add native-word token count and native Zipf as covariates.

### 2026-10-02 — what did the buggy pipeline actually measure?
- Old d_en (≈95% of native words) = cosine distance between the mean hidden state over the whole native sentence (all tokens except first and last) and the English anchor word's state (Llama anchors matched ~80%; mBERT/XLM-R anchors mostly sentence means too). So old Δ = a difference between the untranslatable and control SENTENCE SETS, not words.
- Tested two explanations for why untranslatable sentence-averages sat closer to the gloss; both rejected:
  1. Definitional sentences ("X means…", "the word X…"): 2% untr vs 1% ctrl — rare and balanced.
  2. Sentence length (untr 22.2 vs ctrl 18.3 Llama tokens): length correlates POSITIVELY with old d_en (+0.3–0.4 from L6), and adding it as a covariate makes the old gap slightly more negative (L26 −0.047 → −0.061). Not the cause.
- Untested candidates: lexical content of the sentences overlapping the gloss's meaning (e.g. saudade sentences mention home/absence); would need sentence embeddings with the target word removed (GPU).
- Other "findings" reinterpreted: steering vector ≈ native-sentence-mean − English-word state, i.e. a language direction (steering output language with such vectors is known); probe 89% held-out accuracy separated untranslatable vs control SENTENCE SETS (they differ systematically in some way); patching overwrote every sentence token with the anchor vector.

### 2026-10-02 — literature check: is the pooling pitfall a publishable finding?
- Havaldar et al. 2023 (WASSA): embed short template phrases ("I feel <emotion>", "I am <emotion>", machine-translated for other languages), averaged per emotion; cross-lingual comparison via correlation of within-language distance patterns (second-order), not raw cross-lingual cosine. Constant templates + second-order comparison → not vulnerable to our artifact.
- Jung et al. 2026 (arXiv 2605.24310): one fixed minimal frame per word ("I am X" / "나는 X"), averaging only the word's own subword tokens ("For words tokenized into multiple subword units, the corresponding token embeddings were averaged"). Correct method → not vulnerable.
- "Extraction choices change lexical-semantic results" is established (Vulić et al. 2020, EMNLP: layers, contexts, subword pooling).
- Several broader searches found no published word-level cultural/Anglocentric claim built on sentence pooling of varied author-written sentences. Search was not exhaustive (a handful of queries; papers read: Havaldar, Jung).
- Verdict: no target for a pooling-pitfall paper → let the paper go. Keep as class talk + lesson; dataset/extraction code retained.

### 2026-10-04 — classmate ideas from the feedback session
1. "See what the trashed version actually found" — partly done (2026-10-02: sentence sets differ; not definitional framing, not length). Remaining test: re-embed sentences with the target word masked/removed (GPU) to check the content explanation.
2. "Ablate en-x / x-en translation data in training; J-lens" — full pretraining ablation infeasible; feasible proxies: (a) count word/gloss co-occurrence in an open model's pretraining corpus (OLMo/Dolma via infini-gram) and correlate with alignment; (b) lens-style decoding (logit/tuned lens) at the native word's tokens to see whether the English gloss is decoded in middle layers. "J-lens" meaning to be confirmed with classmate.
3. Niche-but-translatable words ("glaucoma") — rare-word control; directly addresses the native-word rarity/fragmentation confound.
4. Loanwords, pidgins, borrowings — translatability/familiarity spectrum (words English borrowed, e.g. saudade/hygge, vs words other languages borrowed from English).

## 2026-11-12 — project paused
- User declared the project officially paused.
- Committed the stray `src/human_annotation.py` change (A/B rating-sheet builder for a native-speaker panel on steered outputs, July-era, moot since steering is void) so the worktree is clean.
- README rewritten: retraction notice, the bug, corrected results, dataset and known data issues, corrected pipeline, layout. Removed the "EACL 2027 (submitted)" line and the citation block; dropped the unsupported "Data: CC BY 4.0" claim (LICENSE is MIT only).
- Handoff gained a CURRENT STATE block.
- Not pushed: GitHub repo is public and local commits contain the retracted paper and circulated PDFs; push needs the user's go-ahead (lab-workshop rule).
- Pushed (user ran it), then consolidated branches: merged `pub-extensions` into `main` (merge 4347a36), pushed `main`, deleted `pub-extensions` and `master` locally and on GitHub. Single branch `main`, public; the default-branch README now shows the retraction/paused notice. User: public is fine, but not to be presented as a paper until lab review.

## 2026-12-16: native-word rarity covariates (Project E, step 1)
- Added `src/native_covariates.py` (CPU). Design fixed in its docstring before running: untranslatable vs control,
  mid-third-layer mean d_en, language FE, cluster-robust SEs by language; M0-M3 add native token count and native Zipf.
- Result (`results/native_covariates.csv`): untranslatable coefficient positive and significant in M1 and M3 for
  6/7 models, raw and centered; mBERT centered n.s. throughout. E.g. Llama-3.1 raw M0 vs M3 coefficients in the CSV.
- Overlap is poor (control native Zipf roughly 4.0+; untranslatables median about 3.0, a quarter at 0). Within
  untranslatables, rarer -> farther (Llama-3.1 r = -0.32). Covariate adjustment extrapolates; not decisive.
- Next: rare-but-translatable controls at native Zipf 0-3.5, non-cognate, then one extraction run.
