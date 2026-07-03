# Referee-Style Evaluation: "Cultural Semantic Flattening (Δ_L) in Multilingual NLP Models"

## TL;DR
- **Submit to BlackboxNLP 2026 (direct deadline July 17, 2026), not EMNLP Findings.** The paper is squarely on-topic for the workshop, which explicitly values effect sizes, controls, and rigor; the "EMNLP Findings via August ARR" plan is infeasible for the 2026 cycle because EMNLP 2026's ARR deadline (May 25) and commitment date (Aug 2, 2026) have effectively passed, so an ~Aug 3 ARR submission feeds EACL 2027, not EMNLP 2026.
- **The headline "training-regime dissociation" is the paper's most interesting claim but also its most vulnerable**: Aya Expanse 8B is NOT the "same architecture as Llama-3" — it is built on Cohere's Command-R family with a different tokenizer and heavy post-training (SFT + multilingual preference training + model merging), so the sign flip is confounded by architecture, tokenizer, and alignment. The paper's own subword-coverage regression suggests tokenizer fragmentation, not training-data balance per se, may drive the sign.
- **Honest acceptance odds: ~60–70% at BlackboxNLP** (after fixing the architecture error and reframing the LoRA causal result as the headline) **vs. ~25–35% at a \*ACL Findings-level bar.** The new experiments roughly double the workshop probability versus the bare Δ_L finding, but gains are capped by the Aya confound and the diffuse, multi-model evidence structure.

## Key Findings

**Venue fit.** BlackboxNLP 2026 is the 9th edition of the Workshop on Analyzing and Interpreting Neural Networks for NLP, co-located with EMNLP 2026 in Budapest (workshop date Oct 28/29). Its 2026 call lists, among in-scope topics, "Adapting and applying analysis techniques from other disciplines, such as neuroscience, to analyze high-dimensional vector representations," "Mechanistic interpretability," "Analysing the linguistic properties captured by contextualised word representations," and "Testing if interpretable information can be decoded from internal representations" — this paper hits all four. The workshop also runs a 2026 **Special Track on "Reproducibility and Reliability in Interpretability Analyses"** that explicitly encourages "submissions that apply appropriate controls (e.g., random baselines), report effect sizes, and test generalization across datasets and model configurations." The paper's frequency controls, anchor-sensitivity checks, and honest nulls align unusually well with that ethos. This is a strong, well-targeted fit.

**Acceptance selectivity.** BlackboxNLP does not publish an official acceptance rate, but proceedings front-matter gives computable figures: BlackboxNLP 2024 accepted 35 archival papers from 91 submissions (~38.5% archival; the ACL Anthology lists 36 papers), and BlackboxNLP 2025 reported 99 total submissions with ~33 papers in the proceedings (~33% computed). So the workshop is somewhat *more* selective than the generic "40–50% workshop" proxy — roughly one-third archival acceptance. For comparison, EMNLP main-conference acceptance was 22.2% in 2025 (1,811/8,174 per CS Conf Stats), and EMNLP Findings historically adds roughly another ~20% (EMNLP'23 Findings was 22.9%), so a Findings-level bar is materially higher than the workshop.

**Timeline reality.** ARR moved from 8-week to 10-week cycles starting May 2025 (reducing from 6 to generally 5 cycles a year). The official ARR dates table shows EMNLP 2026 = ARR deadline May 25, 2026 / commitment Aug 2, 2026, and EACL 2027 = ARR deadline Aug 3, 2026 / commitment Oct 11, 2026. Therefore an August ARR submission cannot be committed to EMNLP 2026 Findings; its first viable conference home is EACL 2027. BlackboxNLP itself offers two lanes: the **direct submission deadline of July 17, 2026** (via OpenReview) and an **ARR pre-reviewed commitment deadline of August 28, 2026** (notification Sept 8, camera-ready Sept 20). Critically, BlackboxNLP's policy disallows dual submission with EMNLP (including ARR), so the author must pick a single lane.

**Literature positioning.** The work sits in a crowded, fast-moving space. Havaldar et al. (2023, WASSA, "Multilingual Language Models are not Multicultural") established that "embeddings obtained from LMs (e.g., XLM-RoBERTa) are Anglocentric, and generative LMs (e.g., ChatGPT) reflect Western norms, even when responding to prompts in other languages" — the source of the DBS metric the paper benchmarks against. Wendler et al. (2024, ACL Long, pp. 15366–15394; an ACL 2024 Best Paper) established the English-pivot account for the Llama-2 family, with evidence suggesting "the abstract 'concept space' lies closer to English than to other input languages." Most importantly, **Brinkmann et al. (2025, NAACL Long; arXiv 2501.06346) train SAEs on exactly Llama-3-8B and Aya-23-8B** and conclude that "even models trained predominantly on English data can develop robust, cross-lingual abstractions of morphosyntactic concepts" — i.e., the internal lingua franca is concepts, not English words. This both overlaps with and partially undercuts the paper's "flattening toward English" framing, and the paper's own cross-lingual anchor result (Llama's interlingua is 1.71× farther from English than from other high-resource anchors) actually *agrees* with Brinkmann. Adjacent SAE-multilingual work (Deng et al., ACL 2025, "Unveiling Language-Specific Features…via Sparse Autoencoders"; SAE-LAPE, 2025) and tokenizer-fairness work (Petrov et al. 2023; Rust et al. 2021; Ahia et al. 2023) are also directly relevant. The specific operationalization — matched untranslatable/control pairs with a per-layer Δ_L — does appear novel, but its conceptual contribution is incremental relative to this body of work, and one of these competing groups (Aaron Mueller, a Brinkmann co-author) is a BlackboxNLP 2026 organizer.

## Details

### A. Is the Aya training-regime dissociation coherent enough to be the headline?

**No — not as currently framed.** The dissociation is the paper's most striking result, but the claim that "training regime — not architecture or scale — drives the effect" is not adequately supported, because the comparison is confounded on at least three axes that the paper conflates:

1. **Architecture is NOT held constant.** Per the official CohereForAI/aya-expanse-8b model card, Aya Expanse "focuses on pairing a highly performant pre-trained Command family of models" — its config metadata literally reports `general.architecture: command-r`, `block_count: 32`. This is an entirely different lineage from Meta's Llama-3. They share only superficial scale (≈8B params) and depth (32 layers); attention configuration, normalization, embedding width, vocabulary, and pretraining corpus all differ. The paper's assertion of "same 32-layer architecture as Llama-3, same parameter count" is **factually incorrect** and a reviewer who knows these models will catch it immediately. This is the single most damaging issue in the paper.

2. **Tokenizer is NOT held constant — and the paper shows the tokenizer predicts the effect.** The paper reports Aya's mean subwords per English anchor = 1.917 (less fragmented than all others) and a monolingual regression of Δ_L on fragmentation (Pearson r = −0.639, p = 0.047). That result cuts against the training-regime story: it suggests the *sign* of CSF tracks tokenizer fragmentation, and Aya's less-fragmented tokenizer is an obvious alternative cause of its positive Δ. The paper cannot simultaneously use fragmentation as a mechanism and claim training regime is the driver while leaving the tokenizer uncontrolled across families.

3. **Post-training differs.** The model card states Aya Expanse's "Post-training includes supervised finetuning, preference training, and model merging" across 23 languages. If it is being compared against base/MLM models, the sign flip could reflect alignment/instruction tuning rather than pretraining-data balance.

Because of these confounds, the cross-family Aya comparison is essentially correlational. The genuinely cleaner causal evidence is the **LoRA double dissociation**: native-text LoRA on Llama-3 reduces flattening in 31/32 layers and ~4× more than the English-text control LoRA (L6: native improves Δ by +0.0157 vs. English +0.0038), while native LoRA barely moves Aya (+0.0015, already at ceiling). That experiment holds architecture, tokenizer, and scale fixed and varies only the fine-tuning data — exactly the manipulation the headline claim needs. **Recommendation: demote the Aya cross-family comparison to supporting evidence and promote the LoRA result to the causal headline.** Reframe the thesis as "training-data composition is *associated* with the sign of CSF, and native-language fine-tuning *causally* reduces flattening," which the evidence actually supports.

### B. Does the expanded evidence package address typical reviewer objections to the bare Δ_L finding?

**Partially — it is a large improvement, but it also introduces new problems.** The most predictable objections to a bare geometric-probing result are (i) it's a tokenization/frequency artifact, (ii) it's a distance-metric/anchor artifact, and (iii) it's correlational. The package addresses these unevenly:

- **Frequency confound — well handled.** Controls have higher Zipf frequency yet sit farther from English anchors, so the effect runs *against* the frequency confound. This is a genuinely strong rebuttal and should be foregrounded.
- **Tokenization — double-edged.** The subword regression neutralizes a "trivial fragmentation" dismissal in one sense but hands reviewers a competing mechanistic account (it's tokenization, not "culture") in another. Needs careful framing.
- **Causality — strongly improved** by the LoRA interventions (see A).
- **Behavioral grounding — improved but thin.** MLM anchor intrusion (mBERT p=0.049, XLM-R p=0.0008) and surprisal corroborate the geometry, but only on encoder models; the NLI pilot is a bounded null (P(entailment) ≈ 0.358 vs. 0.380, p=0.246) and the Havaldar DBS comparison is same-direction but non-significant (controls DBS=0.022 vs. untranslatables 0.156, p=0.514).
- **New coherence problem: mechanisms are tested on non-overlapping model sets.** SAE analysis is on Gemma-2-2B (not any of the four core models), surprisal on mBERT/XLM-R/Aya, MLM intrusion on mBERT/XLM-R only, LoRA on Llama-3/Aya. No single model receives the full battery, so the narrative reads as a federation of suggestive results rather than one converging case. Reviewers will flag this directly.

### C. The 3–5 most significant vulnerabilities a competent reviewer will identify

1. **The Aya "same architecture" error and the resulting confounded dissociation (Section A).** Fatal if unaddressed; merely embarrassing if reframed around LoRA. Highest priority.
2. **Construct validity and effect magnitude.** "Untranslatable" is treated as a clean binary, but the anchor/gloss for an untranslatable word is researcher-defined — the metric partly measures annotation choices. Anchor sensitivity (r = 0.536–0.692) means a substantial share of variance moves with anchor choice. Absolute Δ_L values are small (≈ −0.05 to −0.106); peak Cohen's d does reach −0.781 (Llama L1) and −0.627 (XLM-R L2), but most layers show small effects. The interpretive leap from small geometric gaps to "cultural semantic flattening" is large and will be probed.
3. **Multiple-comparisons inflation.** Reporting robustness as "X/Y layers significant" across 12–32 layers without correction overstates reliability. Reviewers will want FDR/Bonferroni correction and effect sizes with confidence intervals rather than layer-counting as the headline robustness statistic.
4. **Residual lexical confounds beyond frequency.** Untranslatable words plausibly differ systematically in part-of-speech, character length, polysemy/sense count, concreteness, and morphological complexity. Only frequency is controlled, and only 3 context sentences per word limits within-word estimation. This is the most tractable objection to neutralize and among the most likely to be raised.
5. **Overlap with and partial contradiction by Brinkmann et al. (2025) and Wendler et al. (2024).** The paper's own cross-lingual anchor result (interlingua not specifically English) aligns with Brinkmann's "concepts, not English words" conclusion, which sits in tension with the "flattening toward English" narrative. Without explicit positioning, reviewers familiar with these papers — including a BlackboxNLP 2026 organizer — may view the contribution as incremental or internally inconsistent.

### D. What the paper does well (strengths reviewers will reward)

- **A crisp, novel operationalization** of a timely question (the geometry of Anglocentric/cultural bias) via matched untranslatable/control pairs and a per-layer metric. The matched-control design is more rigorous than much prior Anglocentrism work.
- **Breadth**: four model families (mBERT, XLM-R, Llama-3, Aya Expanse) plus ten language-specific BERTs, 212 words across 29 languages, with convergent methods spanning geometric, behavioral, and causal evidence.
- **Genuine causal evidence** via LoRA interventions with a control-LoRA comparison — exactly the move beyond correlational probing that BlackboxNLP prizes, and the paper's strongest single asset.
- **Strong confound discipline**: the frequency confound runs against the finding; anchor sensitivity, sentence-variation CV (4–9%), training-data-size non-predictiveness, and a typology-distance null are all reported honestly.
- **Honest reporting of nulls and trends** (NLI null, Havaldar DBS null, Aya surprisal p=0.051 trend) — good epistemics that map directly onto the workshop's reproducibility/reliability special-track values.

## Recommendations

**Primary venue decision: target BlackboxNLP 2026 direct (July 17, 2026).** It is the best-calibrated home: on-topic, rigor-valuing, archival in the ACL Anthology, ~33–39% acceptance (achievable for a paper this thorough), and reachable on the timeline even without prior advisor review. Drop the "EMNLP 2026 Findings via August ARR" plan on feasibility grounds. If you prefer the conference route, target **EACL 2027** via the ~Aug 3, 2026 ARR deadline and use the longer runway for the confound work below. Do **not** attempt to dual-submit to BlackboxNLP archival and EMNLP/ARR simultaneously — it is disallowed by the workshop.

**Staged work plan, ordered by impact/effort ratio:**

*Must-do before July 17 (high impact, low effort — writing/analysis only):*
1. **Correct the Aya architecture claim and reframe the thesis around the LoRA causal result.** Replace "same architecture as Llama-3" with "comparable scale and depth, different model family (Command-R lineage)," and explicitly list tokenizer and post-training (SFT + preference training + merging) differences as limitations.
2. **Add multiple-comparison correction and report effect sizes with CIs**; stop using "N/M layers significant" as the robustness headline.
3. **Add a Related Work paragraph positioning against Brinkmann et al. (2025) and Wendler et al. (2024)**, pre-empting the "concepts, not English" counterargument and reconciling it with your own cross-lingual anchor result.

*Should-do (medium impact, medium effort):*
4. **Add lexical confound controls** (POS, character length, polysemy/sense count, concreteness) and show Δ_L survives — this neutralizes the most likely single objection.
5. **Run the SAE analysis (or the full method battery) on at least one of the four core models.** Llama-3-8B has public SAEs (OpenSAE / Llama-Scope), which would close the "mechanisms tested on different models" gap and directly strengthen the SAE-narrowing claim.

*Nice-to-have (lower priority):*
6. Push the LoRA experiment toward an actual induced sign flip on Llama-3 via balanced-data continued tuning, converting the dissociation from correlational to causal.
7. Do not over-invest in the NLI/downstream pilots; report the null cleanly and move on.

**Benchmarks/thresholds that would change the recommendation:** If item (1) cannot be reframed convincingly (e.g., the LoRA-as-headline pivot is rejected) *and* item (4) shows Δ_L is largely explained by length/POS/polysemy, the paper drops toward reject even at the workshop and should be reconsidered as a focused negative/methods note. Conversely, if (5) reproduces the SAE-narrowing effect on a core model *and* (4) confirms robustness to lexical confounds, the paper becomes competitive at a \*ACL Findings bar and the EACL 2027 route becomes worthwhile.

**Acceptance-probability assessment (calibrated judgment):**
- **Before the new experiments** (bare per-layer Δ_L on four models, no SAE/LoRA/MLM/dissociation): ~30–40% at BlackboxNLP, ~10–15% at a Findings bar. A single descriptive geometric probe with small effects would have read as "interesting but thin and possibly an artifact."
- **After the new experiments, as currently written** (with the architecture error intact): ~50–60% at BlackboxNLP, ~20–25% at a Findings bar. The LoRA causality and confound discipline help substantially, but the factual Aya error and the diffuse multi-model structure are live reject risks.
- **After the must-do fixes** (architecture corrected, LoRA as headline, corrections + positioning added): ~60–70% at BlackboxNLP, ~25–35% at a Findings bar.
- **Delta from the new experiments: roughly +20–30 points at the workshop and +10–15 at the conference bar** — a genuine, material improvement, but one capped by the Aya confound and incremental conceptual novelty rather than a transformation into a clear accept.

## Caveats
- BlackboxNLP does not publish an official acceptance rate; the ~33–39% figures are computed from proceedings front-matter (2024: 35 archival/91 submissions; 2025: ~33 proceedings papers/99 submissions) and should be treated as estimates, not official statistics. The 2023 submission count is not published.
- Acceptance-probability estimates are my calibrated judgments, not measured base rates; they assume the must-do fixes are made and competent-but-skeptical reviewing.
- The BlackboxNLP 2026 dates (July 17 direct deadline; Aug 28 ARR commitment) and the Reproducibility special-track wording were taken directly from the live BlackboxNLP 2026 call-for-papers page; an automated re-check flagged the site as possibly still redirecting to 2025, but the 2026 CfP and dates page were confirmed live and are the authoritative source.
- Architecture details for Aya Expanse 8B (Command-R lineage, 32 layers) are drawn from the official model card and quantization metadata; exact hidden-dimension figures vary across secondary sources, but the core point — that it is a different family from Llama-3 — is unambiguous.
- I did not see the paper itself or the prior reviewer comments; this evaluation is built from the structured summary provided plus external venue and literature research, so specific methodological details (e.g., the exact distance metric and anchor-selection protocol) may differ from what I infer.


# User Reply
Yes — there's a prior simulated peer review. It was not from an actual conference submission; it was an LLM-generated referee evaluation targeting EMNLP 2026 Findings, which we had done in the previous session. The full report is attached.
Reject-level:

G1 (no behavioral downstream task): Addressed with MLM anchor intrusion test — rank of English anchor token is significantly worse for untranslatables (mBERT p=0.049, XLM-R p=0.0008). The confusion ratio was not significant, but the rank signal is real.
G2 (missing citations to Jung 2026, Schut 2025, Havaldar 2023, Wendler 2024, Dumas 2025): Not addressed — this is a writing task, no text has been written yet.
Strengthen-level:

G3 (monolingual result needs subword coverage test): Addressed — Pearson r=−0.639 (p=0.047), plus Aya as an additional data point on the same axis.
G4 (control LoRA): Addressed — native LoRA 4× more effective than English LoRA.
G5 (non-English anchor analysis): Already existed from a prior session (anchor_lang.py).
Nice-to-haves:

Aya replication: Addressed and exceeded — sign flip, patching, surprisal, LoRA all run.
Human judgment study: Hasn't been addressed.
Low-resource words: Addressed — Yoruba, Quechua added; Swahili, Tagalog, Inuktitut already present. Beyond what the review asked: Havaldar DBS metric applied to our word sets, Havaldar NRC 32 words through Δ_L, 4-model comparison figures including training-regime dissociation plot, Aya LoRA double dissociation, Aya surprisal reversal. The full text of the prior review is the long document the user pasted at the start of this conversation — you can treat that as the referee report.
What is the highest tier conference we could get this paper into?


# Claude Reply
That's the wrong question to ask first, and I'll explain why.
The prior review and my evaluation converge on the same structural diagnosis: the paper has a framing problem that precedes a venue problem. Until G2 is resolved — meaning the paper actually has a written argument that positions it against Wendler, Schut, Dumas, Havaldar, and Jung — you cannot know what tier the paper is competing at, because the contribution claim is still unwritten.
Here's what I can say concretely about tier ceiling given current experimental state:
The experiments, as run, are sufficient for EMNLP Findings. The mechanism stack (activation patching + SAE + LoRA double dissociation + subword regression + MLM behavioral signal) is substantially above what Findings typically requires from interpretability submissions. The effect sizes are real. The robustness suite is unusually disciplined.
The experiments are probably not sufficient for EMNLP main on their own, for two reasons that more experiments won't fix: (1) the NLI null is still the only downstream propagation test, and the MLM anchor intrusion result, while real, is a probing result on the encoder, not a downstream consequence in the sense reviewers want; (2) the Aya "architecture" confound — even reframed correctly around LoRA — leaves the training-regime headline weaker than a main-venue causal claim needs to be.
The actual ceiling question is this: Can the written paper frame the mechanism stack as the primary contribution, differentiate cleanly from the five prior works, and make a coherent causal argument that doesn't lean on the Aya cross-family comparison? If yes, EMNLP Findings is realistic at ~35-45%. If that reframe also produces a crisp "untranslatables are mechanistically distinct from ordinary concepts" thesis that holds up in the abstract and intro, there's a non-trivial shot at main (~15-20%).
What I'd actually recommend: write the related work section and intro first, show it to your advisor, and let the framing dictate the venue target -- not the other way around. The experiments are done. The paper isn't.


# User Reply
Could I elevate the experiments to a higher tier?


# Claude Reply
Yes, but the ceiling depends on which gap you're actually trying to close. Let me be specific about what "higher tier" means experimentally for this paper.

**The gap between Findings and main EMNLP is primarily the downstream consequence problem.** The MLM anchor intrusion result is a probing signal, not a consequence -- it shows the geometry matters in prediction space, but a main-venue reviewer will still ask "does this affect anything a user cares about?" One well-chosen downstream task closes this. The strongest candidates given your existing infrastructure:

- **XL-WiC** (cross-lingual word-in-context): tests whether models correctly distinguish word senses across languages. If untranslatables show worse cross-lingual sense disambiguation than controls, that's a direct behavioral consequence with an existing benchmark and clean operationalization.
- **Cross-lingual definition generation**: prompt the model to define an untranslatable word in its native language, measure whether the output is Anglocentrically distorted (e.g., via back-translation similarity to the English gloss vs. native-speaker definitions). Requires human annotation or a strong automated proxy, which is why it's harder.
- **BLEnD or XCOPA cultural reasoning**: existing benchmarks where cultural grounding matters. Less clean mechanistically but more legible to reviewers as "real task."

XL-WiC is probably your highest impact/effort ratio here.

**The gap between EMNLP and ACL main is the causal architecture problem.** ACL main interpretability papers in 2024-2025 (Dumas, Wendler, Brinkmann) all have a cleaner causal spine than this paper currently does. To reach that tier you'd need either:

- An actual induced sign flip -- take Llama-3, continue pretraining on a multilingual-balanced corpus subset, show Δ_L moves toward positive. This is expensive (compute + time) and probably out of scope given your timeline and resources.
- A probing classifier intervention -- train a linear probe to identify the "English-anchor direction" in Llama-3's residual stream, ablate it, measure whether Δ_L changes. This is the lightweight version of the above and would take 1-2 weeks of focused work. If it works cleanly, it's a genuinely novel causal contribution.

**What the SAE analysis currently lacks** -- and what would most elevate it -- is feature-level interpretability: can you identify which specific SAE features fire more for untranslatables vs. controls, label them (Neuronpedia has Llama-3 annotations), and show they're semantically English-anchored? That moves the SAE result from "untranslatables are sparser" (a statistical observation) to "untranslatables activate feature X which encodes [English semantic content]" (a mechanistic claim). That's the difference between a supporting result and a headline result.

**Honest ceiling assessment with additional experiments:**

| Additions | Realistic ceiling | Estimated probability |
|---|---|---|
| Current state + writing fixes only | EMNLP Findings | 35-45% |
| + XL-WiC downstream task | EMNLP Findings / main borderline | 45-55% Findings, 18-25% main |
| + XL-WiC + SAE feature labeling | EMNLP main competitive | 25-35% main |
| + All above + probing ablation | ACL main possible | 20-30% ACL main |

The honest answer is that ACL main is reachable but would require roughly 6-8 more weeks of focused experimental work, which puts you past BlackboxNLP and into the EACL 2027 / ACL 2027 timeline. Whether that tradeoff is worth it depends on whether this is going to be a dissertation chapter -- if so, the additional work is justified and the paper gets stronger with each pass. If it's a side project you want to close out, EMNLP Findings via BlackboxNLP is the right calibration.