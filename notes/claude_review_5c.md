## Third-Round Review: The Rebuttal Has Outrun the Manuscript

This is now a paper that is arguing better than it is written. The third version contains submission-breaking production errors that make portions of the primary result literally unreadable, while simultaneously the rebuttal continues to make commitments — to additions, corrections, and expansions — that do not appear in the actual document. A reviewer reading v3 in isolation, without the rebuttal letter, would be unable to evaluate the paper's signature contribution.

---

### I. The Paper Has Been Submitted With Missing Numbers Throughout Its Core Claim

This is not a minor formatting issue. The primary behavioral result — the steering experiment — is stated numerically in the abstract, contributions section, main text, figure captions, and limitations, and in every instance the numbers have been replaced with placeholder symbols. A non-exhaustive list from v3:

- Abstract: "native-response rate →" — the headline result has no number
- Contributions §3: "native-response rate →)" — same
- §4.2.2: "at α =, anti_flatten raises the native-response rate → ( of languages across six families)" — the alpha value, the rate, and the language count are all missing
- Figure 2 caption: "a peak of at α = (→)" — peak rate and alpha both absent
- §4.3: "flips output language (→ at α =, / languages)" — three missing values
- Footnote 3: "Of the non-switching languages, have only one or two test words" — count missing
- Footnote 4: "Refitting the axis...reproduces the effect (0.00 → 0.38 at α =)" — alpha missing
- Limitations: "partial (/ languages): the native-response rate rises to a plurality ()" — both missing

The numbers existed in v1 and v2 (0.00 → 0.42 at α = 0.04, 12 of 21 languages). They have been removed from v3, presumably during some revision or anonymization step, and have not been restored. **A reviewer cannot evaluate the paper's causal claim — its most important contribution — because the evidence for it has been erased from the document.** This alone warrants a request for correction before any substantive review could conclude.

Additionally, Footnote 1 (explaining the L32 reversal) contains the citation placeholder "(?)" — a missing reference for the claim about final-layer residual behavior.

---

### II. Promised Revisions From the Rebuttal Are Not in the Paper

The rebuttal made four specific editorial commitments. None appear in v3.

**Commitment 1:** "We acknowledge the §3.3 text should have been visibly updated and will strengthen it." Section 3.3 in v3 reads: *"Model cards do not give exact proportions, so we read this split as a dissociation, not a controlled manipulation (the models also differ in tokenizer and post-training)."* This is verbatim identical to v1 and v2. The dissociation disclaimer appears in expanded form in the Limitations section, but the first-mention in §3.3 — where most readers encounter the model grouping — is unchanged for the third consecutive version.

**Commitment 2:** "We have added a brief statement to [the pre-specification of the abstract-only analysis] effect." Appendix B in v3 reports the 90th-percentile threshold (threshold = 2.57) but contains no statement that this threshold was pre-specified prior to seeing results. The promise to add this statement was not fulfilled.

**Commitment 3:** "We note [the emotion-universality confound] explicitly in Limitations as a residual confound orthogonal to the concreteness analysis." The Limitations section of v3 discusses construct validity, length confounds, concreteness, dataset sparsity, steering partiality, langdetect, the SAE null, and the model comparison. It does not mention the emotion-universality confound — the concern that controls cluster around emotional primitives with inherently superior cross-lingual representations for reasons independent of translatability. This was the sharpest remaining critique from the second round; the rebuttal acknowledged it could "not be fully refuted" and promised to add it. It is absent.

**Commitment 4:** The frequency-axis and training-volume-axis controls are mentioned in the rebuttal as new additions. They do appear in §4.2.2 in v3, which is a genuine improvement. However, because of the numerical placeholder problem (issue I above), the actual native rates for these controls are unreadable — they appear in the surrounding prose as expected zeros but are embedded within placeholder-heavy text that a reviewer cannot fully parse.

---

### III. Inconsistency Between Table 1 and Body Text on Aya

This is a third-version recurrence of a second-version problem. Table 1 reports Aya L30 with p_match = .059 and Verdict = "**survives**." The body text in §4.4.1 now reads: "Aya L30 adjusted p = 0.014, **matched permutation marginal**." The table says "survives"; the text says "marginal." These cannot both be correct as presented, and a reviewer comparing them will flag this as a framing inconsistency regardless of which characterization is accurate. The rebuttal in round two raised this exact point; it has not been resolved.

---

### IV. Where the Rebuttal's Logic Is Genuinely Sound

To be fair to the argument, independent of the manuscript's production state:

**The quadratic length argument is logically coherent,** if its key premise holds. The claim is that adding a quadratic within-language length term strengthens the category coefficient (β: −0.020 → −0.027) because the nonlinear length variance runs against the category signal. If untranslatables and controls are distributed such that the quadratic component of length–distance correlates negatively with the untranslatability label, this is the correct interpretation. The rebuttal asserts this without reporting the sign and significance of the quadratic term itself, which is an avoidable gap — but the logical structure is sound and the argument is falsifiable.

**The frequency-axis and training-volume-axis controls are the right additions.** If native rate = 0.00 at α = 0.04 for both linguistically-motivated alternative directions, that is a meaningful specificity result. It rules out two of the most obvious alternative mechanisms for what the steering axis could be tracking. This should have been in v1 and the fact that it took three rounds to appear is unfortunate, but it is a real improvement.

**The script-specificity falsification for Russian/Korean** (Japanese 3/3, Greek 1/1, Arabic 1/2 switching despite non-Latin script) is a good addition. Naming their resistance as "uncharacterized" rather than explained is more honest than what appeared in earlier versions.

---

### V. Vulnerabilities That Are Acknowledged but Still Structurally Damaging

**The emotion-universality confound is the most important unresolved issue** now that the rebuttal has acknowledged it cannot be refuted with current data. The concern is precise: emotion words like *joy*, *sadness*, and *fear* are cross-linguistic universals with cross-cultural neural analogs, and the cross-lingual representations of such words may be inherently more aligned across languages — not because they are "translatable" in the relevant sense, but because they index evolved affective primitives that model training reliably picks up. The matched-pair design tests untranslatables (culturally specific, semantically diverse) against controls that cluster entirely in this emotionally universal space. The confound is not about concreteness — it is about whether the controls' superior cross-lingual geometry reflects translatability or emotional universality. The concreteness analysis does not touch this. The rebuttal said this would be added to Limitations; it was not. A reviewer with any background in cross-cultural psychology or affective neuroscience will raise this independently.

**The BLEnD null still has no satisfying resolution.** The rebuttal's position — that rendering register and factual recall are separable, so the geometric lever moving the former without affecting the latter is "interpretable" — is plausible as a framing, but it means the paper has identified a mechanism that causally controls output language while leaving the quality of cultural knowledge output unchanged. The contribution is therefore confined to the layer at which the model decides *in what language* to express a concept, not *how well* it expresses it. This is a narrow claim relative to the paper's framing around "cultural flattening" — a term that implies degradation of cultural meaning, not merely code-switching behavior.

**The construct validity circularity remains the principal open problem and it cannot be closed by any of the existing analyses.** The rebuttal correctly identifies native-speaker grounding as the necessary test. Until that test is run, all evidence that the paper's geometric finding tracks something humanly meaningful — rather than just tracking the imprecision of English glosses — is indirect. The four converging lines of evidence (probe, patching, LoRA, steering) are all measuring properties of a model's geometry; they do not establish that the geometry corresponds to a construct that native speakers would recognize as cultural semantic distortion.

---

### VI. Observations That Have Not Been Raised in Any Round

**The Discussion section has been removed entirely in v3.** The v2 §5 "Discussion" (containing "Why the U-shape?" and "Intervention implications") has been eliminated, with its content partially absorbed into the Conclusion. This may be a space constraint, but it removes the paper's interpretive framing and the account of why a bipartite layer profile is the *expected* signature of two processing stages. Without the Discussion, the paper presents a phenomenon but no longer explains why the U-shape pattern should be theoretically expected, making the pattern more empirical and less theoretically grounded than v2.

**The tokenizer-fragmentation correlation (r = −0.639, p = 0.047) is still treated as confirmatory evidence** in Related Work, but the sample is 10 language-specific BERT models — a correlation with n = 10 at p = 0.047 is very close to the significance threshold and should either be more heavily caveated or given a confidence interval. This result appears in the same section in all three versions without strengthening.

**The activation patching result (§4.2.1) is underdescribed across all versions.** The claim that untranslatables "respond less to patching than controls in all four models" is stated with two example numbers (Llama-3 L6: 0.518 vs 0.545; Aya: 0.522 vs 0.580). These absolute differences are small, and no significance test for the patching difference is reported. The result is used as one of the "four converging lines of evidence" for output-preparation localization, but it is the weakest-documented of the four.

---

### Net Verdict After Three Rounds

The paper's scientific trajectory has been positive: the rebuttal has been intellectually honest, the new controls (quadratic length term, frequency/volume axes, concreteness-matched subset) are real improvements, and the Limitations section has grown appropriately. The authors have engaged the critique seriously at every turn.

But the document before the reviewer in v3 is not a submittable manuscript. The numerical placeholder problem means the paper's primary empirical claim cannot be evaluated. The promised additions to §3.3, Appendix B, and Limitations are missing. The Aya table/text inconsistency persists. The L32 footnote has a missing reference. These are not substantive scientific issues — they are production failures — but they are severe enough that the reviewer cannot recommend acceptance of this version on any grounds.

Setting the production problems aside and judging the underlying science: the paper is approaching, but has not yet reached, the evidentiary threshold for its strongest claims. The causal steering result with linguistically-motivated controls would be the strongest evidence in the paper if the numbers were present and the emotion-universality confound were addressed. The construct validity problem is correctly identified as the principal limitation and correctly deferred to future work. The contribution — phase-specific localization of a geometric phenomenon in output-preparation layers, with causal behavioral consequence on output language — is real, even if its downstream significance for cultural understanding remains unestablished. Whether that is sufficient for acceptance at a main conference track is a judgment about the venue's threshold for mechanistic findings without downstream validation.

The paper should not be accepted in its current v3 form, but a corrected v4 that restores the numerical values, adds the promised Limitations text on emotion-universality, updates §3.3, and resolves the Aya table inconsistency would be in a substantially stronger position for a final decision.