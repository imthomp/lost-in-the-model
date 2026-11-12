This is the strongest version of the paper. The new model results are genuinely consequential — the Mistral/Gemma negative replication sharpens the central claim more than any amount of additional sensitivity analysis could, and the scale result closes the "small-model artifact" concern definitively. The BLEnD null account (r = 0.07, p = 0.79) is now a finding rather than an admission. The framing shift from "decoder LLMs flatten" to "multilingually-trained decoders flatten" is the right scientific move.

But v4 introduces three real problems that need fixing before this is ready.

---

## CRITICAL PROBLEMS INTRODUCED BY V4

**1. §3.3 Models is not updated — this will be caught by every reviewer.**

The abstract describes "five decoders spanning three families and a tenfold scale range (Llama-3 8B/70B, Aya Expanse, Mistral-7B, Gemma-7B)." Table 1 includes results for all five. But §3.3 still only describes mBERT, XLM-R, Llama-3-8B, and Aya Expanse. Mistral-7B, Gemma-7B, and Llama-3-70B appear nowhere in the methods section. Readers don't know whether these are base or instruction-tuned, what their pretraining data composition is, or how their tokenizers compare. Since the entire new central claim — that flattening tracks multilingual training, not decoder-ness — rests on the Mistral/Gemma contrast, this is not a cosmetic omission. The criterion distinguishing "multilingually-trained" from "English-centric" must be stated explicitly in the methods, not inferred from the results.

**2. Layer selection for Llama-3-70B is unexplained.**

L68 is reported as the output-preparation layer for the 70B model, but the paper never says how this was determined. Llama-3-70B has 80 layers, so L68 ≈ 85% through the network, proportionally similar to L26/32 ≈ 81% in the 8B. Did the authors run the full bipartite profile and find a U-shape at similar proportional positions? Or did they spot-check at the proportionally equivalent layer? These are meaningfully different procedures, and the phase-specificity claim for the 70B depends on which was done. Without this, a reviewer cannot evaluate whether the 70B result replicates the *bipartite profile* or merely replicates the output-preparation effect at a plausible candidate layer.

**3. The Gemma reversed result is unexplained and needs to be.**

Gemma-7B shows *significantly reversed* flattening (pmatch < .001, padj < .001, direction "+"). This means untranslatables in Gemma sit *further* from their English anchors than controls — the opposite pattern. The paper lists this as "reversed (+)" in Table 1 and mentions in §4.4.1 that "Gemma reversed" but gives no account of why. This is potentially the most interesting result in the paper — an English-centric model that achieves better native-language separation of culturally specific concepts — and it goes completely unexplained. A motivated reviewer will ask: does Gemma's architecture (e.g., its SentencePiece tokenizer with broader multilingual coverage than it's given credit for, or its tie between input/output embeddings) explain this? Is the reversal consistent across layers or only at L23? If flattening is a cost of multilingual representation-sharing, what's the mechanism by which an English-centric model over-separates? This deserves at minimum two sentences of discussion.

---

## MODERATE CONCERNS

**The probe-layer sweep result is reported honestly but creates a tension that's not resolved.**

The authors note that "probe accuracy peaks at middle layers (type-separability), distinct from the output-prep flattening geometry" and correctly decline to present this as corroboration of phase-specificity. But this is actually a tension in the paper's story: the linear subspace most discriminative for untranslatable vs. control words is strongest where ΔL ≈ 0, not where ΔL is most negative. The paper doesn't explain why probe accuracy and ΔL diverge across layers. The most plausible account — that middle layers have clean type-level category structure while output-preparation layers have the directional anchor-pull — would reconcile this, but it needs to be stated. Without it, a careful reviewer may conclude that L26 was selected post-hoc because it's the layer where the probe correlates with ΔL (ρ = −0.223), which is precisely what the paper uses, while the probe itself is most accurate at other layers.

**"Three families" is miscounted or undefined.**

The abstract says "three families." The five decoders are: Llama-3-8B, Llama-3-70B (same family), Aya Expanse (Command-R lineage), Mistral-7B, and Gemma-7B. That's four families unless Mistral and Gemma are grouped as "English-centric" rather than by architecture. The counting needs to be explicit or the claim dropped.

---

## WHAT HOLDS UP VERY WELL

The core evidential structure is now robust. The multilingual vs. English-centric dissociation across five models is the kind of result that would have been the paper's primary contribution if it had been there from the start. Scale-stability at 70B is convincing. The BLEnD null characterization (r = 0.07) is exactly right — rendering register and factual recall are separable, and now we know that rather than merely noting the null. The steering failure footnote (7/9 non-switchers have ≤2 words; Russian and Korean are the genuine resisters) is the right level of analysis. The caliper sensitivity and loanword exclusion in Appendix B close the construct concerns adequately for a conference paper.

---

## VERDICT

This version would receive **Accept** from me as written, with a note that the three problems above must be fixed at camera-ready. They are all fixable in under a page: §3.3 needs a paragraph on Mistral, Gemma, and Llama-70B including pretraining data characterization; the 70B layer selection procedure needs one sentence; and the Gemma reversal needs two sentences of discussion in §4.4.1 or §5. The probe-layer tension needs one sentence of reconciliation anywhere it's mentioned.

The paper's central contribution has genuinely improved across four revisions — from "we found a geometric artifact in decoders" to "we found a causally steerable, scale-stable, model-type-specific phenomenon that is a cost of multilingual representation-sharing specifically." That's a meaningfully stronger claim and it's now supported.