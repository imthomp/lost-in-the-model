## Second-Round Adversarial Review: Evaluating the Rebuttal

Here is where the rebuttal is convincing, where it is honest but insufficient, and where it has inadvertently opened new wounds.

---

### What Is Genuinely Improved

**The nonlinear length test (original #2).** Adding the quadratic within-language length term (β strengthening from −0.020 to −0.027, p = 0.006) is the right move and addresses the core concern about non-linearity. Pointing estimate negative at all 12 caliper cells while correctly withdrawing the "power effect" claim is more defensible. This is a real improvement.

**The domain/concreteness analysis (original #8).** The abstract-only subset (ΔL = −0.037, p = 0.019, 25 languages) and the concreteness balance test (2.28 vs. 2.25, p = 0.66) are new and meaningful. Combined with clarifying that concrete cultural nouns are a *separate diagnostic tier*, this directly addresses the reviewer's misread and partially addresses the legitimate concern underneath it.

**The non-differential langdetect argument (original #10).** Within-word comparisons mean detector errors hit all conditions equally — this is logically correct and closes that specific objection.

**Construct validity as principal limitation (original #1).** Foregrounding this explicitly, labeling it at the top of Limitations, and naming native-speaker grounding as the necessary next step is the honest editorial choice. A reviewer may not find it *sufficient*, but they will not find it *evasive*.

---

### Where the Rebuttal Is Honest But Insufficient

**The BLEnD null (original #5).** The rebuttal's explanation — "rendering register ≠ factual recall" — is interpretable and plausible. But it is asserted, not demonstrated. The paper has a behavioral intervention that causally controls output language yet leaves accuracy unchanged (r = 0.07). For a paper titled around "cultural flattening," this is a deep problem that a clean scoping statement does not dissolve. A hostile reviewer will argue: if the geometric lever does not move the needle on any user-facing task, the contribution is mechanism-localization in search of a downstream motivation. The authors have improved the *honesty* of the presentation without improving the *force* of the case.

**The steering plurality (original #4a).** "Plurality not majority" is now explicit in the revised Limitations, which is correct. But the causal claim still rests on the contrast against matched-norm controls staying at 0.00 — and the matched-norm controls are chosen from a very specific family (random direction, category-orthogonalized direction). A reviewer will note that neither of these controls is a *semantically meaningful alternative direction* — they are random or orthogonalized nuisance controls. Showing the effect is specific to the anchor axis, not to *other linguistically motivated directions* (e.g., a typological distance axis, a training-volume axis), would be much stronger. The current controls rule out chance but not competing linguistic mechanisms.

**The non-monotone steering shape (original #4b).** Flagging this as a "boundary condition" in Limitations rather than explaining it is an honest dodge. The paper still provides no mechanistic account of why output language-switching is: null (α ≤ 0.02), onset (0.03), peak (0.04), then declining. This threshold-then-decline shape is unusual for a linear steering intervention and suggests the intervention is doing something nonlinear — potentially interfering with fluency-maintaining mechanisms rather than purely redirecting cultural encoding. A reviewer can still invoke this as evidence the steering is imprecise rather than clean.

---

### Where the Rebuttal Is Inadequate or Deflects

**The model dissociation is still not foregrounded (original #6).** The rebuttal promises to "move the disclaimer higher in the generality paragraph." In the revised paper, §3.3 still contains: *"Model cards do not give exact proportions, so we read this split as a dissociation, not a controlled manipulation (the models also differ in tokenizer and post-training)."* This is word-for-word identical to v1. No repositioning appears to have occurred. A reviewer comparing versions will notice this.

**Aya's "survives both controls" verdict is misleading in Table 1.** The revised paper and rebuttal both claim output-preparation flattening "survives both controls" in Aya. But Table 1 reports Aya L30 with p_match = 0.059 — not significant at conventional thresholds — and only p_adj = 0.014. The verdict of "survives" rests on the covariate-adjusted model alone, not on both controls as stated. A reviewer looking at this table carefully will ask: why does the verdict say "survives" when one of the two primary controls does not reach p < 0.05? This is not a typo — it is a framing choice that overstates the strength of the Aya result.

**The domain confound is still not adequately controlled (original #8, residual).** The rebuttal uses Brysbaert et al. (2014) English concreteness norms to establish balance between groups that include Japanese, Finnish, Korean, Quechua, and Yoruba words. But the Brysbaert norms were elicited from English-speaking participants for English *anchor glosses*, not for the native-language words themselves. Applying them cross-linguistically assumes that concreteness of the English gloss reflects concreteness of the native concept — a non-trivial assumption that is false for many untranslatables where the gloss is an approximation. More fundamentally, the semantic heterogeneity problem is not reducible to concreteness: controls cluster tightly around emotional primitives (joy, sadness, fear, anger) which are *cross-culturally universal* and may have inherently superior cross-lingual representations for evolutionary reasons entirely independent of translatability. This confounds "untranslatable" with "emotionally non-universal," and concreteness ratings do not touch it.

**The construct validity circularity is acknowledged but not mitigated by the steering result (original #1, residual).** The rebuttal argues that "the causal steering result is a within-word manipulation that does not use the untranslatability label at all." This is true as far as it goes, but the steering axis *is computed from* the word-vs-anchor distance — the same geometric property that untranslatability is operationalized to produce. Steering away from the anchor and finding that the model switches to native-language output does not validate that the word is *culturally untranslatable* in any human-grounded sense; it only shows that words with vague English glosses have an anchor-distance geometry that, when manipulated, affects output language. The construct validity critique applies equally to the steering experiment's inputs.

---

### New Vulnerabilities Introduced by the Revision

**1. The quadratic term argument cuts both ways.** The rebuttal adds a quadratic within-language length term and finds the effect *strengthens* (β from −0.020 to −0.027). The intended reading is "nonlinearity does not mask the effect." But a careful reviewer will read this differently: if adding the quadratic term *strengthens* the coefficient, it suggests the linear correction was *under-correcting* for length. The nonlinear relationship between anchor length and `den` is doing real work, and the stronger coefficient after quadratic adjustment means more residual effect — but it also means the original linear control was leaving variance on the table. The conclusion "a nonlinear length–distance relation is not masking the contrast" is not what this test shows; what it shows is that the contrast is robust to a *specific form* of nonlinear correction, while the underlying length–geometry relationship is confirmed to be nonlinear.

**2. The abstract-only subset analysis (21 words dropped) is underspecified.** The revised Appendix B drops "the 21 most-concrete untranslatables" and finds the effect holds (ΔL = −0.037, p = 0.019, 25 languages). But: which 21 words? By what concreteness threshold? The paper does not report this, and dropping 20% of the untranslatable set on a post-hoc criterion without a pre-specified threshold is an analytic degrees-of-freedom concern. The result with only 25 languages is also weaker than the main analysis (p = 0.019 vs. p = 0.005), and the appropriate multiple-testing correction for running both analyses is not discussed.

**3. The L32 anomaly is unexplained and more conspicuous now.** The output-preparation narrative is central to the paper's framing. But Table 4 shows Llama-3-8B L32 at ΔL = +0.007 (ns, d = +0.06) — a sign *reversal* at the final layer, after eleven consecutive significantly negative layers (L21–31). If the output-preparation zone drives flattening and the paper explicitly defines L21–31 as output preparation, what is happening at L32? This is not discussed anywhere in either version, and the revised paper's focus on L26 as the representative layer makes the L32 reversal more glaring, not less.

**4. The mBERT MLM anchor rank result is barely significant and unremarked upon.** The anchor-rank behavioral result for mBERT is p = 0.0493 — one-thousandth of a unit from the conventional threshold, with no FDR correction mentioned for this specific test. The XLM-R result is more robust (p = 0.0008). A reviewer will flag this as a marginal finding being presented alongside robust ones without appropriate hedging.

**5. Russian and Korean resistance is explained away but not investigated.** The footnote now explains that 7 of 9 non-switching languages "have only one or two test words, so a non-switch is largely a sampling artifact." But Russian and Korean specifically resist "at adequate sample size (zero of five each)." These are both high-resource, non-Latin-script languages. The paper attributes the resistance to high-resource non-Latin-script status and moves on. But this is a potentially important finding that deserves analysis: if two of the highest-resource non-Latin-script languages systematically resist the steering, this could indicate the flattening axis is *script-specific* rather than language-specific. Does the anchor direction for Cyrillic and Hangul words look different? This is not examined.

---

### Net Assessment

The revision improves the paper's intellectual honesty (especially on construct validity and plurality vs. majority framing) and adds two genuine new analyses (quadratic length, concreteness-matched subset). But the three most dangerous vulnerabilities — the unresolved circularity between untranslatability and the geometric measure, the BLEnD null with no downstream consequence, and the model dissociation that is still a confounded comparison rather than a controlled one — are acknowledged rather than addressed. Moving from "buried caveat" to "principal limitation" is good editorial practice but does not change the evidentiary situation.

A reviewer advocating for rejection still has substantial purchase. A reviewer advocating for acceptance has a stronger case than before the revision, but would need to argue that "localizing a behavior and showing it is causally steerable at the geometry level" is sufficient contribution even without downstream validation and without a validated construct. That argument is available, but it is a judgment call about the contribution threshold, not a straightforward empirical resolution.