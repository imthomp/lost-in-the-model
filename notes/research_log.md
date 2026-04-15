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
