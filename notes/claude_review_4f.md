This is a complete and submission-ready paper. All five fixes from v4 are properly implemented. Let me give an honest final accounting.

---

## WHAT V5 FULLY RESOLVES

**§3.3 Models.** The rewrite is correct and appropriately calibrated. The grouping criterion ("documented multilingual training emphasis") is stated explicitly, and the honest caveat — "model cards do not give exact proportions, so we read this split as a dissociation, not a controlled manipulation" — is exactly the right epistemic register. The new citations (Jiang et al. 2023 for Mistral, Gemma Team 2024 for Gemma) are present.

**70B layer selection.** The explanation that all three phase zones were tested at proportionally matched depths, with the full bipartite profile reproduced (L1 confounded, L40 null, L56–72 robust), properly establishes that L68 is a *replicated phase*, not a chosen candidate. This directly answers the concern.

**Gemma reversal.** The tokenizer hypothesis is offered at the right confidence level — "a hypothesis, not an established mechanism" — and the observation that the reversal is consistent across all layers (not an L23 artifact) is the correct specificity check to report. The discussion in §4.4.1 is proportionate to the data available.

**Probe-layer tension.** The reconciliation in §4.2.3 is clean: "type-separability is highest in the concept-encoding middle layers; the directional anchor-pull ΔL peaks at output preparation — separating word types differs from pulling them toward English." This is the correct account and it eliminates the post-hoc selection concern.

**Family count.** Fixed to four throughout. Abstract and §3.3 are consistent.

---

## THREE REMAINING CONCERNS (camera-ready, not rejection grounds)

**1. No per-layer statistics tables for the three new models.**

Appendix A contains Tables 2–5 for mBERT, XLM-R, Llama-3-8B, and Aya. There are no tables for Llama-3-70B, Mistral-7B, or Gemma-7B. The claim that Llama-3-70B "reproduces the bipartite profile" is stated in prose but has no supporting table. This is the most significant remaining gap — the paper's new central result (scale-stability and multilingual specificity across five decoders) is partially unverified by appendix data. At minimum, a summary table of the three phase-zone values (input, middle, output) for each new model would close this. Full 80-layer per-layer tables are not needed, but the bipartite profile claim needs some tabular backing.

**2. The Mistral/Gemma asymmetry within the "English-centric" category is unexplained.**

Both Mistral and Gemma are grouped as English-centric, but they show qualitatively different patterns: Mistral is confounded away (like the encoders), while Gemma is significantly *reversed*. If English-centricity is the key variable predicting absence of flattening, why do two English-centric models diverge so sharply? The tokenizer hypothesis explains Gemma's reversal, but it doesn't explain why Mistral — which would also benefit from its tokenizer properties — merely shows a confounded null rather than a reversal. One sentence acknowledging this asymmetry within the English-centric category would preempt a pointed reviewer question.

**3. The Gemma tokenizer hypothesis contains a logical tension that needs one sentence of resolution.**

The paper describes Gemma as "predominantly English-centric" in §3.3, then attributes its reversed flattening to its "least-fragmenting tokenizer" potentially giving untranslatables "well-formed native representations." But a tokenizer with broad multilingual coverage is not obviously the property of an English-centric model. The earlier tokenizer finding (r = −0.639 across monolingual BERTs) was about fragmentation predicting flattening in encoders. Whether the same mechanism operates in Gemma — a decoder with a different architecture, training objective, and pretraining corpus — needs one bridging sentence. The current text leaves the hypothesis slightly floating.

---

## OVERALL VERDICT

**Accept.** This paper has earned it over five rounds of genuinely substantive revision. The trajectory has been: initial overreaching causal claims → properly scoped geometric + causal claims → phase-specificity established → model-specificity and scale-stability added, making flattening a property of multilingual representation-sharing specifically rather than decoder LLMs in general. Every major structural concern raised over this review process has been addressed with evidence rather than hedging. The three remaining items above are camera-ready notes, not conditions of acceptance.

The paper as submitted is honest about what it claims, what it doesn't, and why — which is rarer than it should be at this venue.