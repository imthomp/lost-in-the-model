This is a genuinely conscientious revision, and credit is due where it's earned. But let me go through every concern systematically.

---

## CONCERNS PROPERLY ADDRESSED

**The α sweep (previously: tuned single-point hyperparameter).** This is the clearest win. Figure 2 now shows the full curve across α ∈ [0.01, 0.08], revealing a clear threshold structure (null at ≤0.02, onset at 0.03, peak at 0.08, then declining). This is what a defensible steering figure should look like.

**The in-sample artifact concern.** Footnote 2 now provides a held-out word validation: refitting the axis on a disjoint training split and applying it to 24 held-out words reproduces the effect (0.00 → 0.38 at α = 0.08). This directly addresses the concern that the steering vector was computed on the same words used for evaluation.

**The orthogonality null distribution.** This was my sharpest technical critique and v2 delivers a proper response: against a random-pair baseline of 89.3°, the observed 84° sits 6.7σ below orthogonal (p < 10⁻⁵). This transforms a qualitative claim into a quantified one, and it's the right move.

**LoRA training data disclosure.** The corpus is now specified: 636 native-language sentences (the same per-word sentences used to measure ∆L) and 125 English anchor sentences. The downstream evaluation concern is also partially addressed via footnote 4 (native LoRA lowers held-out perplexity −51% / −47%), ruling out a pyrrhic intervention.

**Alternative anchor stability (decoder).** Llama-3.1 r = 0.77 at L26 is now reported, and the paper correctly notes "stability is highest for the decoder where the effect is load-bearing." This is a materially better framing.

**Encoder/decoder contrast.** The Limitations now explicitly concede: "because encoders and decoders differ in objective, scale, and how we read out representations (mean-pooled tokens vs. residual stream), the encoder/decoder contrast is a comparison of observations, not a controlled manipulation of architecture." Honest, and accurate.

**Construct validity, dataset sparsity, fame confound, 14-word probe, DBS framing.** All now acknowledged in Limitations with appropriate hedging. The DBS reframing as "complementary granularity, not a deficiency" is correct and more scholarly.

---

## CONCERNS ACKNOWLEDGED BUT NOT SOLVED

**Untranslatability operationalization.** The Limitations now say: "Untranslatability is operationalized lexicographically rather than by inter-annotator agreement; the property is graded, and some items (e.g. saudade, Schadenfreude) carry partial English currency." Acknowledging a problem is not fixing it. There is still no IAA score, no crowdsourced gradient, no sensitivity analysis on items with high partial English currency. The circularity I raised — that longer anchors are partly *definitionally* a consequence of untranslatability — is noted but never tested for its effect on results.

**Dataset sparsity.** The Limitations say per-language estimates are "indicative rather than definitive." Fine, but the per-language matched analysis (n ≈ 26–28 languages, which is the paper's *most stringent test*) is still the evidentiary backbone of the main claim. Calling it indicative in the Limitations while foregrounding it as primary in the Results is having it both ways.

**Caliper matching criteria.** Still unjustified. Why |∆len| ≤ 3 and |∆zipf| ≤ 1.0? These choices determine which language-pairs survive matching and therefore what n the matched analysis operates on. No sensitivity analysis over caliper width appears.

---

## NEW CONCERNS INTRODUCED BY V2

**The headline steering result is now weaker, not stronger.** The peak dropped from 0.00 → 0.42 at α = 0.04 (v1) to 0.00 → 0.30 at α = 0.08 (v2) — a lower rate requiring double the steering magnitude. Whether this reflects a corrected analysis or a changed experimental setup is unexplained. A revised figure that quietly degrades the paper's centerpiece result demands a sentence of explanation.

**The orthogonal-category direction now leaks.** Figure 2 caption states: "the orthogonal-category (≈84°) control leaks only at extreme α." This is genuinely new and substantively damaging. If the probe direction and flattening axis are 84° apart — 6.7σ from random, p < 10⁻⁵ as the paper just argued — then the orthogonal direction should have zero behavioral effect at *any* α. The fact that it leaks at high α means one of three things: (a) 84° is not functionally orthogonal in terms of behavioral influence; (b) high-magnitude steering is non-specific regardless of direction; or (c) the specificity claim for the flattening axis is overstated. None of these alternatives are discussed.

**The BLEnD null result.** The Conclusion now discloses: "in a preliminary BLEnD test, steering away from the English anchor lowered English-anchored output without improving answer accuracy." This is a direct null on the practical consequence of the paper's main intervention. It means the geometric lever identified does not translate to task-level cultural fidelity improvement — the entire §5 "Intervention implications" discussion now hangs in the air. The paper buries this finding in the last paragraph of the Conclusion rather than addressing it as a genuine negative result in the Results section.

**LoRA circularity is now explicit but unresolved.** The disclosure that the LoRA was trained on the exact 636 sentences used to measure ∆L is important. The paper calls this "a specificity check on where fine-tuning moves flattening, not a deployable remedy" — but this framing understates the problem. You cannot claim that output-preparation flattening is the "trainable locus" if the fine-tuning data is the measurement data. The finding is that you can reduce the ∆L of a word by training on sentences containing that word. This is nearly tautological and the paper's treatment of it as a causal insight about architectural trainability is not justified.

**Jung et al. reclassification.** In v1, Jung et al. (2026) appeared under "Concurrent work." In v2 they appear under "Prior work on the geometric phenomenon," with the reference entry changed to "Prior work establishing the geometric phenomenon for Korean–English." This is a significant quiet revision. If the authors determined Jung et al. was not concurrent, they should explain why — either they became aware of it after initial submission (in which case "concurrent" was accurate at submission), or they've now recognized it predates their work (in which case the repositioning raises priority questions). The change with no explanation is more conspicuous than the original claim.

---

## SUMMARY VERDICT

The revision improves transparency substantially and resolves several specific technical criticisms — the orthogonality null, the α sweep, and the held-out steering validation are genuine additions. But the paper's *actual evidentiary position* is now arguably weaker than v1: the headline steering result dropped from 42% to 30%, the orthogonal control now leaks, the BLEnD null reveals the geometric lever doesn't improve task performance, and the LoRA's circularity is disclosed but not resolved.

What v2 has done is replace overconfident framing with honest hedging — which is admirable scientifically but doesn't fix the underlying structural problems. The causal claims still substantially outrun what the methodology can support. **My recommendation remains Major Revision**, with the BLEnD null result, the orthogonal leakage, the LoRA circularity, and the weakened headline rate now foregrounded as the primary obstacles to acceptance.