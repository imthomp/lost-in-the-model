# Peer-Review Evaluation: "Lost in Translation or Lost in the Model?" — Cultural Semantic Flattening (Δ_L) in Multilingual Language Models

## TL;DR

- **Realistic placement is Findings of EMNLP 2026 or BlackboxNLP 2026, not main EMNLP** — the package of mechanistic evidence is genuinely interesting and unusually thorough for a class project, but the headline geometric finding has been independently anticipated by Jung et al. (arXiv 2605.24310, May 23, 2026) for Korean emotion "gap" words and by Havaldar et al. (WASSA 2023) for emotion concepts more broadly, so the framing must shift away from "we discover Anglocentric geometry of untranslatables" toward "we causally explain it."
- **The two most likely reject-level concerns are (a) framing/differentiation from Wendler 2024, Schut 2025, and Jung 2026, and (b) the brittleness of the NLI behavioral test** (near-identical P~0.36–0.38 for both conditions is a negative result that, as currently presented, undermines rather than supports a "this has downstream consequences" narrative).
- **The monolingual-BERT result (7/10 models more flattened than mBERT) is an asset, not a liability** — but only if the paper explicitly reframes Δ_L as a measurement of *English-anchor accessibility in the encoder* rather than as a causal consequence of multilingual training. Treated correctly it is the single most surprising and publishable finding in the paper; treated wrong it lets reviewers conclude the causal story is broken.

## Key Findings of This Review

1. **Acceptance probability**: Findings of EMNLP 2026 ≈ 35–45%; main EMNLP 2026 (analysis/interpretability) ≈ 10–18%; BlackboxNLP 2026 ≈ 65–80% as currently composed. Numbers conditional on addressing the gaps below.
2. **One reject-level gap** (downstream-task evidence) and **three strengthen-level gaps** must be addressed before the ARR May 25, 2026 cycle.
3. **Differentiation from Wendler 2024 is currently blurry; differentiation from Havaldar 2023 is sharper but underdeveloped; the new concurrent prior art (Jung et al. 2026, Schut et al. ICLR 2025) needs to be cited and bracketed within the introduction.**
4. **The mechanistic triple (activation patching + Gemma-Scope SAE features + LoRA causal intervention) is the paper's true differentiator** and should be foregrounded; the geometric Δ_L should be demoted to a calibration measurement supporting those analyses.

---

## 1. ACCEPTANCE PROBABILITY

### Findings of EMNLP 2026: ~35–45%

**Pulling up:**
- The mechanism stack is unusually layered for a class project: activation patching, SAE features over Gemma-Scope, surprisal, LoRA causal intervention, monolingual baselines, frequency confound test, typology regression. This is roughly the volume of analysis EMNLP Findings reviewers expect from a competent interpretability submission.
- EMNLP 2025 accepted 1,811 papers out of 8,174 submissions, for an acceptance rate of 22.2% combined main + Findings (per CS Conf Stats). For analysis/interpretability submissions that bring causal interventions on top of correlational geometry, Findings rates tend to run somewhat above this combined number.
- The robustness suite (anchor sensitivity, sentence variation, frequency working against the effect, training-data-size non-significance) is exactly what analysis-track reviewers ask for in rebuttals; having it in v1 inoculates against a major class of critique.
- Cohen's d up to −0.78 with significance in 11/12, 17/24, and 22/32 layers respectively for mBERT, XLM-R, and Llama-3-8B is a robust effect size.

**Pulling down:**
- The headline finding has at least one concurrent paper anticipating it (Jung et al., arXiv 2605.24310, May 23, 2026: 94% of 4000 embedding spaces show "gap words" have weaker cross-lingual nearest-neighbor alignment than non-gap words for Korean–English emotion concepts). A reviewer who knows this paper will mark novelty down substantially unless the proposed paper cites it as concurrent and re-frames around the mechanism stack.
- Havaldar et al. (WASSA 2023; per shreyahavaldar.com the paper "won best paper at ACL's Workshop on Computational Approaches to Subjectivity, Sentiment & Social Media Analysis [WASSA 2023]") already established "Anglocentric anchoring" of multilingual emotion embeddings, though via a different metric (within-model pairwise-distance correlation, not direct cosine-to-translation). Any reviewer in cross-cultural NLP will demand a direct comparison.
- The NLI behavioral pilot is currently a **negative result presented as a positive one**: P~0.36–0.38 for *both* conditions means the geometric effect does **not** flow to NLI predictions in any detectable way. As written, this is reject-bait — reviewers will say "your geometry has no behavioral consequence." It must be reframed as "the geometric effect is not visible in pure entailment probabilities, which is itself informative about where the bias does and does not propagate" and supplemented with at least one task where it *does* propagate.
- The monolingual-BERT comparison (7/10 monolingual BERTs more flattened than mBERT) directly contradicts the most natural causal reading of the paper ("multilingual training causes flattening"). Without surgical reframing this will be cited as a flaw rather than a finding.
- "Class project being upgraded" is not a flaw per se, but the writing/scope is likely to read as such unless heavily polished — Findings reviewers do notice.

### EMNLP 2026 main (Analysis/Interpretability): ~10–18%

EMNLP main acceptance has historically run around 22–25% overall, but the interpretability/analysis track at EMNLP has been the most competitive track for several years. Per arXiv:2406.12618 (Gururaja et al., 2024, Figure 1), interpretability and analysis papers across ACL/EMNLP combined grew "from 90 papers in 2020 to 160 papers in 2023 (a growth rate of 77.8%). This is the highest growth rate among these tracks," which corresponds to higher per-submission rejection in this subarea.

For main acceptance the paper would need:
- A causal claim that survives the monolingual-BERT counter-evidence,
- A demonstrated downstream consequence (the NLI null currently kills this),
- Differentiation from Wendler 2024, Schut 2025, Dumas 2025, and Jung 2026 that is clear in the abstract,
- Mechanistic interventions whose effect sizes are striking (the LoRA "50% gap reduction" is suggestive but not yet impressive enough on its own).

As currently described, my honest estimate is that this would likely be rejected from EMNLP main with reviews in the 2.5–3.5 / 5 range, and recommended for Findings.

### BlackboxNLP 2026 / C3NLP @ ACL 2026: ~65–80%

BlackboxNLP 2026 (the 9th workshop, co-located with EMNLP 2026 in Budapest) is an excellent fit — mechanistic interpretability on a clearly defined phenomenon, with activation patching and SAE feature analysis as core methods. Per blackboxnlp.github.io/2026/call, the special track is titled "Special Track: Reproducibility and Reliability in Interpretability Analyses," inviting submissions that reproduce established interpretability results with rigorous statistical evaluations or additional experiments on untested models and datasets — this track is also a viable angle for the paper, since its monolingual-BERT and cross-model robustness experiments are essentially stress-tests of the Wendler/Schut/Dumas results on a new word class. Per blackboxnlp.github.io/2026/ (accessed May 28, 2026), the direct paper submission deadline via OpenReview is July 17, 2026, the ARR pre-reviewed commitment deadline is August 28, 2026, notification is September 8, 2026, and the workshop is October 28–29, 2026.

C3NLP @ ACL 2026 (San Diego) is a similarly strong fit thematically; submission is via OpenReview at aclweb.org/ACL/2026/Workshop/C3NLP and the workshop topics (cross-cultural considerations, cultural harms of NLP technologies, Anglocentric bias in models) align almost perfectly with the paper's framing.

**Bottom line on placement strategy**: Target ARR May 2026 cycle (deadline May 25, 2026) for EMNLP 2026, opt in for "EMNLP 2026" as the binding venue. If meta-review is 3.75+ commit to main; if 2.75–3.75 commit to Findings; if below 2.75 hold reviews and submit directly to BlackboxNLP via OpenReview by July 17, 2026, or commit ARR reviews to BlackboxNLP by August 28, 2026.

---

## 2. CRITICAL GAPS (prioritized)

### Reject-level (must fix before submission)

**G1. The NLI null result is currently a self-inflicted wound.** P~0.36–0.38 for both conditions means the geometric Δ_L does not translate into entailment behavior, full stop. A reviewer will reasonably ask: "if a representation-space effect of d = 0.78 has no behavioral consequence on the canonical task you chose to test it on, why should I care about Δ_L?" The paper needs either (a) a different downstream task where the effect propagates — strong candidates are cross-lingual word-in-context (XL-WiC), cross-lingual emotion classification (XED), or definition-generation in the target language, where the literature (Havaldar 2023) has already shown emotion-specific Anglocentric effects — or (b) a clear theoretical argument for why NLI is *exactly* the wrong probe (entailment may rely on light lexical-overlap features that swamp deep semantic distortion). Currently the paper appears to do neither.

**G2. Concurrent and prior work on the headline geometric finding must be cited and bracketed.** Jung et al. (arXiv 2605.24310, May 23, 2026) on Korean–English emotion "gap word" cross-lingual nearest-neighbor alignment is essentially measuring a dataset-scale version of Δ_L. Havaldar et al. (WASSA 2023) is the canonical predecessor for Anglocentric anchoring of emotion concepts in multilingual encoders. Schut et al. (ICLR 2025, arXiv 2502.15603) shows that LLMs "make key decisions in a representation space closest to English" with logit-lens and activation steering on French/German/Dutch/Mandarin. Without explicit citation and contrastive positioning in §1 and §2, the headline contribution will be marked as non-novel.

### Strengthen-level (significantly improves acceptance odds)

**G3. The monolingual-BERT result needs an explicit causal-graph reframing.** The fact that 7/10 monolingual BERTs show *more* flattening than mBERT, when interpreted naively, contradicts "multilingual training causes flattening." The paper's current interpretation (monolingual models have impoverished English vocabulary, forcing collapse onto a narrow set of familiar tokens) is plausible but is currently an explanation rather than a tested mechanism. Concrete addition: show that for monolingual BERTs, the per-language Δ_L correlates with English subword-token coverage in that model's tokenizer (counting the number of English anchor tokens that decompose into multiple subwords). If this correlation is strong, the story becomes coherent: "Δ_L measures how compressed the English anchor is in the embedding space; that compression has two sources — multilingual alignment pressure (mBERT) and English-vocabulary impoverishment (monolingual). Untranslatable words probe both."

**G4. LoRA intervention needs a sharper counterfactual.** "Reduces the gap ~50%" is suggestive but ambiguous. Reviewers will ask: (a) is the LoRA fine-tuning destroying the geometry generically (does it also reduce control-to-translation distance, i.e., is it just a baseline shift)?, (b) what is the LoRA's behavioral effect — does it improve performance on a culture-specific downstream task such as XCOPA or BLEnD, or just shuffle embeddings?, (c) is there an "identity-LoRA" control trained on English text, which should not reduce Δ_L if the mechanism is language-specific? Without a control LoRA the intervention is weak evidence.

**G5. The "is it English-specific?" cross-lingual anchor analysis on Llama-3 is currently a one-paragraph claim ("interlingua is not specifically English"). Given that this directly engages the central debate (Wendler 2024 / Schut 2025 / Dumas 2025 / Brinkmann 2025), it deserves a dedicated subsection with quantitative comparison: compute Δ_L using French, Spanish, and Chinese anchors and report whether English anchors specifically minimize Δ_L or whether any high-resource Indo-European language anchor would do equivalently. If English is not unique, the paper should explicitly recast as a "high-resource pivot" phenomenon rather than "English pivot."

### Nice-to-have

- **Replication on Aya-23-8B and Gemma-2-27B.** Aya-23 is the natural counterpoint to Llama-3 (multilingual training but not English-dominated to the same degree); Gemma-2-27B has extensive Gemma-Scope coverage. Adding either would significantly strengthen the cross-model generality claim.
- **A small human-judgment study** (e.g., 5–10 native speakers per language judging whether the model's English-anchored representation captures the cultural meaning) would let the paper claim a connection to human semantic intuitions, which C3NLP reviewers especially value.
- **Discussion of low-resource untranslatables** (Yagan mamihlapinatapai, Tagalog gigil) — currently the word list appears skewed toward European/IE languages; adding 5–10 truly low-resource words guards against a reviewer noting that the result is really about IE-internal Anglocentrism.

---

## 3. FRAMING AND DIFFERENTIATION FROM PRIOR WORK

### Wendler et al. ACL 2024 ("Do Llamas Work in English?")

- **What they show**: Logit-lens on Llama-2 7B/13B/70B with single-token translation prompts (e.g., Français: "fleur" → 中文: ___) reveals that intermediate layers decode the English form of the concept before the target-language form. They identify a three-phase trajectory (input → English-leaning concept space → output language).
- **Critical limitation for our purposes**: Wendler uses *ordinary translatable nouns* (flower, water, ...). They never test culture-specific words and never compute a contrast metric between untranslatable and translatable items.
- **Differentiation as currently written**: Likely too thin. The reader could come away thinking "Δ_L just operationalizes Wendler's English-leaning concept space with a different stimulus set."
- **Recommended sharpening**: The paper should state in the introduction something like: "Wendler et al. (2024) show that the English pivot exists; we ask the next question — does the pivot distort culture-specific meaning differently than ordinary meaning? Our Δ_L is not a measurement *of* the pivot but *through* it, treating untranslatable words as probes that reveal asymmetric compression." This reframes Δ_L as a diagnostic instrument rather than as a re-discovery of the pivot.

### Dumas et al. ACL 2025 ("Separating Tongue from Thought")

- **What they show**: Activation patching with the mean representation of a concept across languages *improves* rather than impairs translation, providing causal evidence for language-agnostic concept representations. Argues *against* a pure English pivot interpretation.
- **Direct relevance**: The proposed paper's activation-patching mechanism (Mechanism 1) is methodologically downstream of Dumas. Critically, Dumas's evidence is in tension with the strict English-pivot reading — concepts are language-agnostic in the middle layers. The proposed paper's finding that "untranslatables are partially English-routed, leaving less room to move under patching" is potentially a powerful refinement: language-agnostic mean representations may be available for translatable concepts but **not** for culture-specific ones, which retain residual English bias. This is a genuinely interesting empirical claim worth foregrounding.
- **Recommended sharpening**: Make the contrast with Dumas explicit. State: "Dumas et al. (2025) show that mean-concept patching preserves or improves translation for ordinary concepts; we show the patchability gap is itself diagnostic — culture-specific concepts resist mean-patching, consistent with their representations being entangled with English in a way ordinary concepts are not." This is a sharp, testable, and citation-worthy claim.

### Havaldar et al. WASSA 2023 ("Multilingual Language Models are not Multicultural")

- **What they show**: With a distance-based similarity (DBS) metric (pairwise within-model distance vectors, Pearson-correlated across language settings), they find that XLM-R and other multilingual encoders exhibit Anglocentric anchoring of 271 Ekman-style emotion words machine-translated into Spanish, Chinese, and Japanese. Mean DBS English↔non-English ≈ 0.44–0.63 for multilingual models vs. 0.06–0.22 for monolingual RoBERTa pairs.
- **Critical similarity**: Same high-level claim (multilingual models anchor non-English semantic content to English). Same model family (XLM-R is in both papers).
- **Critical differences in our favor**:
  - Word list: Havaldar uses **only ordinary translatable emotion words** (Joy, Anger, Sadness, etc.); none of saudade/hygge/hiraeth/mamihlapinatapai/schadenfreude appear in their analysis. Lomas-style positive-lexicography terms are a genuinely different and harder construct.
  - Metric: DBS is a within-model correlation, not a direct cosine to anchor; Δ_L is the direct contrast (cos(untranslatable, English_anchor) − cos(control, English_translation)) on matched pairs.
  - Mechanism: Havaldar has **no** causal intervention, no SAE, no activation patching, no LoRA. The proposed paper's mechanistic stack is genuinely novel relative to Havaldar.
- **Recommended sharpening**: A subsection §2.X titled "Direct comparison with Havaldar et al. (2023)" with one table: their 271 words run through Δ_L, plus the proposed paper's untranslatable list run through their DBS metric. If both metrics agree on the broad Anglocentric direction but only Δ_L cleanly separates untranslatables from controls, that is a clean methodological advance.

### Jung et al. arXiv 2605.24310 (May 2026) — "Discovering Lexical Gaps Using Embeddings from Multilingual LLMs"

- This appears to be **concurrent** with the proposed paper (May 23, 2026 — two days before the ARR May 25 submission deadline). Their finding: in 94% of 4000 embedding spaces, Korean–English gap words show weaker cross-lingual nearest-neighbor alignment than non-gap words; logistic classifier AUC 0.81/0.76.
- **Recommended response**: Cite as concurrent (footnote in §1 + dedicated paragraph in §2). The proposed paper's defensible novelty relative to Jung is: (a) broader coverage (Lomas lexicon, multiple language pairs, not just Korean-English emotion), (b) the mechanism stack, (c) the monolingual-BERT comparison, (d) the LoRA causal intervention. If acknowledged honestly and the mechanism stack is foregrounded, this concurrent paper is not fatal.

### Schut et al. ICLR 2025 ("Do Multilingual LLMs Think In English?")

- **Critical**: Accepted at ICLR 2025. Logit-lens + activation-steering evidence that LLMs make key decisions in an English-shaped representation space for semantically loaded words across French/German/Dutch/Mandarin.
- **Differentiation**: Schut tests *ordinary semantically-loaded words* in *open-generation prompts*. The proposed paper tests a *specific contrast set* (untranslatable vs. control) in a *matched-pair experimental design*. The proposed paper also adds SAE-level mechanism that Schut lacks. **Must be cited prominently** — likely in the abstract, definitely in the first two paragraphs.

### Other relevant recent work to cite

- **Brinkmann et al. NAACL 2025**: SAEs reveal shared grammatical concepts across typologically diverse languages on Llama-3-8B and Aya-23-8B. Counter-evidence to a pure English-pivot story. The proposed paper should cite this and distinguish: morphosyntactic features may be language-agnostic; culture-specific lexical features may not be.
- **Tracing Multilingual Representations in LLMs with Cross-Layer Transcoders (arXiv 2511.10840)**: Recent cross-layer transcoder evidence; uses the term "pivot language" and explicitly mediates between the Wendler/Schut and Brinkmann positions.
- **CultureSteer / Steering LLMs for Culturally Localized Generation**: SAE-based cultural steering. Cite as related-method, distinguish on construct (steering vs. measurement).

### The single sharpest framing angle

The contribution most clearly differentiable from all prior work is:

**"Culture-specific concepts are mechanistically distinguishable from ordinary concepts in multilingual encoders: they recruit a sparser, more English-overlapping SAE feature set; they are less malleable under activation patching with mean-concept representations; and they resist removal under targeted causal intervention. The geometric flattening (Δ_L) is the symptom; the mechanism stack is the diagnosis."**

Frame Δ_L as a *measurement instrument*, not as a *discovery*. This relocates the contribution from the crowded "Anglocentric geometry" space (Wendler / Schut / Jung / Havaldar) to the much sparser "differential mechanism for cultural vs. ordinary concepts" space, where to my knowledge no published paper has staked a claim.

---

## 4. MONOLINGUAL COMPARISON RESULT — ASSET, NOT LIABILITY (with caveats)

**Verdict: This is the single most novel empirical result in the paper. Treated correctly, it can be foregrounded as a headline finding. Treated incorrectly, it sinks the causal story.**

### Why it is an asset

1. **It is counterintuitive and well-controlled.** A reviewer reading "7/10 monolingual BERTs show MORE flattening than mBERT" will pause. Counterintuitive results that survive robustness checks are what gets papers cited.
2. **It triangulates against the trivial explanation** that Δ_L is purely an artifact of multilingual training. If multilingual training caused flattening, monolingual models should show less flattening, not more. The fact that they show more demands a different mechanism.
3. **It connects naturally to a deeper hypothesis**: Δ_L measures *English-anchor accessibility in the encoder's representation space*. Multilingual models have rich English anchors (because they were trained on English text); monolingual non-English BERTs have impoverished English anchors (because English appears only as code-switched fragments in non-English training corpora). Both produce the same *symptom* (untranslatables sit closer to anchors than controls do to translations) but via different mechanisms: multilingual models compress culture-specific meaning onto rich English anchors; monolingual models collapse all English-anchor sentences onto a small set of familiar English-like tokens, which happens to make untranslatable-anchor distance and control-translation distance equally small.
4. **It opens a clean falsifiable prediction**: in monolingual models, Δ_L should correlate with English-subword-token coverage; in mBERT it should correlate with multilingual alignment training pressure. These are testable in v2.

### Why it could become a liability if mishandled

The most natural causal reading the paper currently invites is: "multilingual training → Anglocentric pivot → flattening of culture-specific concepts." The monolingual result *contradicts* this exact causal chain. If left as a footnote or buried in §7 Robustness, a reviewer will say: "Your own data refute your own causal claim. Reject."

### Framing recommendation (specific)

- **Reframe Δ_L in the abstract** as "a geometric measure of English-anchor accessibility" rather than as "a measure of cultural semantic flattening *caused by* multilingual training."
- **Promote the monolingual-vs-multilingual comparison to §1** (or to §2 right after the metric is defined). Treat it as a *finding* rather than as a robustness check.
- **Run one new experiment (G3 above)**: regress monolingual-BERT Δ_L against English-subword-token coverage in each tokenizer. If the correlation is strong (say r > 0.5, p < 0.05), the dual-mechanism story is empirically supported. If the correlation is null, soften the claim but retain the empirical observation as a puzzle worth flagging.
- **Reposition the paper's causal claim** as: "LoRA fine-tuning on native text reduces Δ_L in multilingual models (mechanism: weakening English-anchor compression); we predict but do not yet show that comparable intervention in monolingual models requires expanding English-subword coverage rather than de-aligning representations."

### Does it require additional experiments to be publishable?

For Findings of EMNLP / BlackboxNLP: **No new experiment is strictly required**, but the framing fix is. The current framing makes it look like a contradiction; the proposed framing makes it look like a structural finding.

For EMNLP main: **Yes** — one new experiment is needed, specifically the regression of monolingual Δ_L against English-subword-token coverage (G3 above). This is approximately 1–2 days of work given the existing pipeline and would substantially de-risk the central causal story.

---

## 5. OVERALL VERDICT

This is a methodologically ambitious paper with an unusually thorough mechanistic stack for a class project, and the underlying phenomenon (cultural concepts encoded asymmetrically in multilingual representation spaces) is genuinely worth studying. However, the paper as currently composed is in a difficult position: its headline geometric finding has been anticipated by Havaldar 2023 (different metric, same direction) and is essentially co-discovered by Jung et al. 2026 (concurrent, very similar metric for Korean emotion gap words), while its more original contributions (the activation-patching / SAE / LoRA mechanism stack and the monolingual-BERT comparison) are currently presented as supporting evidence rather than as the headline. With surgical reframing — promoting the mechanism stack and the monolingual comparison, demoting Δ_L to a measurement instrument, and explicitly bracketing the contribution against Wendler 2024, Schut 2025, Dumas 2025, Havaldar 2023, and Jung 2026 — this becomes a credible Findings of EMNLP 2026 submission, with a small but non-trivial chance at main EMNLP if the NLI gap (G1) is replaced with a positive downstream demonstration.

My honest probabilities, conditional on doing the rewrite and at least addressing G1 and G2 before the May 25, 2026 ARR deadline: **Findings of EMNLP 2026 ≈ 40%, main EMNLP 2026 ≈ 12%, BlackboxNLP 2026 ≈ 75%**. The paper is much closer to "publication-ready at a strong workshop" than "publication-ready at main EMNLP." Given the BYU CS 601R origin and a single-cycle turnaround, my staged recommendation is: submit to ARR May 2026 declaring EMNLP 2026 as preferred venue, and if reviews are mixed (which is the modal outcome here), commit to BlackboxNLP 2026 rather than gambling on Findings — BlackboxNLP is a more visible audience for interpretability work, peer-reviewed, on the ACL Anthology, and a substantially better venue for follow-up traction than a borderline Findings paper. The BlackboxNLP 2026 "Reproducibility and Reliability in Interpretability Analyses" special track is an especially clean fit for the paper's monolingual-BERT and cross-model stress-testing of Wendler/Schut/Dumas results.

---

## Recommendations

### Stage 1 — Before ARR May 25, 2026 submission (≤3 weeks of work)

1. **Reframe abstract and §1** around the mechanism stack and Δ_L-as-instrument, citing Wendler 2024, Schut 2025, Dumas 2025, Havaldar 2023, and Jung et al. 2026 in the first 1.5 pages.
2. **Rewrite the NLI subsection** as a null result that bounds where Δ_L does *not* propagate, and add at least one downstream task where it *does* propagate (XL-WiC or cross-lingual emotion classification on the XED dataset are minimum-additional-code options).
3. **Add the English-subword-token-coverage regression** for the monolingual-BERT result (G3).
4. **Promote the monolingual comparison to a numbered section**, not a robustness footnote.

### Stage 2 — If reviewing for main EMNLP / for revision after rejection

5. **Add a control LoRA** (English-text-trained LoRA) to test whether Δ_L reduction is language-specific (G4).
6. **Add non-English anchor analysis** (French/Spanish/Chinese anchors) to make the "is it English-specific?" claim quantitative (G5).
7. **Add Aya-23-8B replication** — Cohere's multilingual-by-design model is the natural counterpoint to Llama-3.

### Stage 3 — If aiming for top-tier visibility

8. **Recruit 5–10 native speakers per language** for a small human-judgment study correlating Δ_L with subjective "the English anchor captures the cultural meaning" ratings.
9. **Extend to truly low-resource untranslatables** (Yagan mamihlapinatapai, Tagalog gigil, Xhosa ubuntu) to demonstrate the effect is not IE-internal.

### Decision thresholds that would change the recommendation

- If ARR meta-review ≥ 3.75 / 5: commit to EMNLP 2026 main, not Findings.
- If ARR meta-review ∈ [2.75, 3.75]: commit to Findings of EMNLP 2026.
- If ARR meta-review < 2.75: withdraw and commit reviews to BlackboxNLP 2026 by the August 28, 2026 commitment deadline, or alternatively submit a polished draft directly to BlackboxNLP via OpenReview by July 17, 2026.
- If reviewers explicitly flag novelty against Jung et al. 2026 as fatal: pivot the framing fully to the mechanism stack and resubmit to BlackboxNLP (where mechanism is the focus and novelty against Jung is automatically secondary).

---

## Caveats

- Acceptance-rate estimates are calibrated to historical EMNLP/Findings rates (EMNLP 2025 = 1,811/8,174 = 22.2% combined main + Findings per CS Conf Stats) and to my reading of how analysis-track reviewers weight novelty, mechanism, and downstream evidence; they are not predictions of any specific committee's decision.
- The Jung et al. arXiv 2605.24310 paper is dated May 23, 2026, two days before the ARR May 25 deadline. If the authors' paper appeared on arXiv first, they have a cleaner concurrent-work defense; if Jung appeared first, the framing must explicitly cite it as prior art. Either way it is not strictly "scooping" the mechanism contributions.
- I have not read the full draft of the paper being reviewed — assessment is based on the structured description in the task prompt. Specific numerical claims (Cohen's d up to −0.78, NLI P~0.36–0.38, 7/10 monolingual BERTs, LoRA ~50% gap reduction) are taken at face value; if any of these are weaker than described in the actual writeup, downstream probabilities shift downward.
- BlackboxNLP 2026 dates are taken from blackboxnlp.github.io/2026/ as accessed May 28, 2026: direct submission July 17, 2026, ARR commitment August 28, 2026, notification September 8, 2026, workshop October 28–29, 2026. C3NLP @ ACL 2026 deadlines should be verified directly on the workshop OpenReview page (aclweb.org/ACL/2026/Workshop/C3NLP) before committing.
- The Gururaja et al. (2024) growth-rate figure ("90 papers in 2020 to 160 in 2023, growth rate 77.8%, highest among tracks") is measured across ACL and EMNLP combined, not EMNLP alone — so it is suggestive but not directly an EMNLP-only acceptance-rate signal.