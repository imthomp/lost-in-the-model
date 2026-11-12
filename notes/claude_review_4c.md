This is a substantially stronger paper after three rounds. I'll be precise about what's done, what the one new problem is, and what residual limitations remain.

---

## WHAT V3 GENUINELY RESOLVES

**LoRA circularity (the sharpest concern).** The held-out LoRA experiment is a real addition. Trained on 113 words, measured on 75 disjoint held-out words: output-prep ΔL drops +0.023 matching the in-sample +0.022, input-routing unchanged at −0.002. The phase dissociation replicates on unseen words. This is the most important new result in v3 and directly falsifies the tautology objection.

**Caliper sensitivity.** Table 6 delivers the 12-setting grid. The result is negative (flattening) at all 12 settings, significant at 9/12. The three non-significant settings are all at |∆zipf| ≤ 0.75 — the strictest frequency tolerance — where n drops to 24–26 languages. The pattern is coherent and the default caliper is defensible. Resolved.

**Loanword exclusion.** Dropping the 5 highest-currency items (saudade, schadenfreude, hygge) strengthens the result to ∆L = −0.045, p = 0.0012. This is the right direction — the concern was that famous loanwords might be driving the effect, and they're not. Resolved and then some.

**BLEnD null.** Now a foregrounded paragraph in Results titled "Downstream scope (a negative result)" with the correct scope framing. The §5 reconciliation ("turning that into downstream task accuracy is a further, unsolved step") is honest. Resolved.

**Orthogonal leakage.** The mechanistic explanation is now in the text at lines 414–419: category direction is anchor-orthogonal at L26 but applied across L21–31, residual overlap accumulates at high magnitude, random never leaks at any α. Turns the apparent crack into corroboration. Resolved.

**Jung framing.** "In independent work, Jung et al." throughout. Neutral and accurate. Resolved.

---

## ONE NEW PROBLEM V3 INTRODUCES

There is a direct contradiction between the figure and the text that was not present in v2 and must be fixed before submission.

The **figure image annotation** reads: *"peak 0.42 @ α=0.04"*

The **figure caption** reads: *"a peak of 0.30 at α = 0.08 (0.00 → 0.30), declining at larger α"*

The **abstract** says: *"native-response rate 0.00 → 0.30"*

The **body text** (§4.2.2, §4.3) says: *"at α = 0.08, anti_flatten raises the native-response rate 0.00 → 0.30"*

These cannot both be correct. Either the curve peaks at 0.42 at α=0.04 and then declines to 0.30 at α=0.08 — in which case the annotation is right and the caption plus all body text are wrong — or the peak is 0.30 at α=0.08 and the figure annotation is a typo. What apparently happened is that the annotation fix was applied to the figure image, but the caption and body text were never updated to match. The result is that a first-year reviewer will catch an explicit contradiction between figure and caption on the most important result in the paper.

The fix is trivial — one consistent number everywhere — but it has to be done.

---

## RESIDUAL LIMITATIONS (ACKNOWLEDGED, NOT RESOLVED)

These are stable known limitations that the paper correctly scopes. I would not reject on any of them, but I note them for completeness.

The caliper grid reveals that the three non-significant settings cluster at |∆zipf| ≤ 0.75. A reviewer could reasonably ask whether the frequency control, at its strictest, already absorbs the effect. The paper doesn't address this directly, though the frequency confound discussion (controls have *higher* Zipf, so the confound works against the finding) is a partial response.

The construct validity problem — no IAA, no graded operationalization — is honestly acknowledged ("we still lack a graded, annotator-validated construct") but unresolved. For a paper making claims about cultural meaning, this will remain a standing target. The loanword exclusion result helps, but a two-annotator reliability check on even a subset of 30 words would materially strengthen the construct claim.

The 14-word English-specificity probe is correctly flagged as "suggestive." No movement here.

Dataset sparsity per language (Inuktitut: 1 word, Yoruba: 2) means the per-language matched analysis is thin at the margins. The caliper table helps — it shows the result isn't sensitive to which languages survive matching — but this is a property of the design, not something fixable within the current paper.

---

## UPDATED VERDICT

**Accept, conditional on fixing the figure/text inconsistency.** That is literally a one-sentence fix. Every structural concern raised over three rounds has been addressed with evidence: the held-out LoRA closes the circularity gap, the caliper grid closes the analyst-degrees-of-freedom gap, the loanword exclusion closes the construct-validity gap, and the BLEnD null is now properly positioned as a scope boundary rather than a buried disclosure. The paper is honest about what it claims and what it doesn't, the causal evidence is now genuinely held-out at every critical juncture, and the remaining limitations are correctly scoped in the Limitations section.