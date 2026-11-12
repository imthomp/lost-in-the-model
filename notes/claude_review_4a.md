This is a strong paper with genuinely novel contributions, but as a hostile Reviewer 2, here's where I'd go for the jugular:

---

## MAJOR CONCERNS

### 1. The "Untranslatability" Operationalization is Circular and Subjective

The central construct — untranslatability — is never rigorously operationalized. The paper says words "lack a single-word English equivalent," verified against Wiktionary and WordNet. But this is exactly backwards: **the anchor length confound the paper spends so much effort controlling is partially definitionally baked in**. Of course untranslatable glosses are longer — that's nearly the *definition* of being untranslatable in this framework. The distinction between the two classes is partly a reflection of gloss construction decisions made by the authors, not an objective property of the words. There's no inter-annotator agreement metric, no crowdsourced validation, no gradient operationalization. *Saudade* has a well-known English loan presence; *Schadenfreude* is in Merriam-Webster. Where exactly is the boundary, and who drew it?

### 2. The Anchor is Doing Too Much Work

The entire ∆L measure compares embeddings to a **single English anchor word per target word**. This is a profound methodological weakness:

- The paper acknowledges untranslatable anchors are 3.8 chars longer on average, then argues this is fine because "anchor length may partially operationalize cultural specificity." This is hand-waving. Longer anchors will behave differently in tokenization, attention, and pooling in ways that are deeply architecture-specific and not just a linear covariate.
- The "two alternative anchors" robustness check (r = 0.54 for mBERT, 0.69 for XLM-R) is frankly not reassuring. An r of 0.54 means roughly 71% of the variance is *not* shared across anchor choices. For a measure that anchors your entire causal claim, this is alarmingly unstable.
- Mean-pooling over target tokens is standard but problematic for morphologically rich languages where the "same word" may span very different numbers of tokens across models with different tokenizers.

### 3. The Causal Steering Claim is Overreached

Section 4.2.2 is the paper's centerpiece, but the claim that "flattening is causally steerable" is substantially overstated:

- The native-response rate goes from 0.00 → 0.42 at α = 0.04. **A 42% success rate is treated as a win.** In 58% of cases, the steering doesn't work. The paper calls this "switches in 12 of 21 languages" — what happened in the other 9 languages? Are there systematic patterns (script type, resource level, morphological type)? This is not discussed.
- The paper acknowledges "strong steering degrades fluency in either direction" and therefore uses **output language** rather than cultural fidelity as the readout. This is convenient: you're measuring whether the model code-switches, not whether it's representing the cultural concept more faithfully. Switching to the native language while still rendering an anglicized gloss of the concept would count as a success by this metric.
- The steering vector is computed from the *same model's activations* on the *same words* used for evaluation. There is no held-out word set for the steering experiment. This is in-sample by construction.
- α = 0.04 is a hyperparameter that appears tuned — the paper says "threshold-like (α = 0.04, not 0.02)" in the Limitations. But we never see the full α sweep, which is critical for evaluating whether this result is robust or fragile.

### 4. The Dataset is Underpowered for Cross-Linguistic Conclusions

- 105 untranslatable words across 28 languages averages **fewer than 4 words per language**. Many languages (Inuktitut: 1 untranslatable, Yoruba: 2) are essentially anecdotes.
- The per-language matched analysis (Section 4.4.1) uses n ≈ 26–28 data points (languages as units). This is a very small N for the paper's "most stringent" test, especially with multiple covariates. The mixed model has at most ~26 observations with anchor length + Zipf frequency as covariates plus random language effects — degrees of freedom are razor-thin.
- The caliper matching criteria (|∆len| ≤ 3, |∆zipf| ≤ 1.0) are stated without justification. Caliper width choices dramatically affect which pairs survive matching, and hence which languages contribute to the result.

### 5. The Encoder vs. Decoder Comparison is Fundamentally Confounded

The paper presents a clean story: encoders show confound-driven effects, decoders show real effects. But:

- The encoder models (mBERT, XLM-R) and decoder models (Llama-3, Aya) differ in architecture, training objective, parameter count, training data, tokenizer, and how representations are extracted. You cannot cleanly attribute the difference in results to "encoders vs. decoders."
- The paper uses **mean pooling over target tokens** for encoders and **residual stream activations** for decoders. These are not equivalent representations and their geometric properties differ systematically.
- The paper acknowledges the Llama-3/Aya comparison is "associative, not controlled." Fine. But the entire encoder/decoder contrast — which underpins the paper's central claim about *where* the effect is real — is equally associative.

### 6. The LoRA Fine-Tuning Evidence is Underdescribed and Undervalidated

Section 4.2.4 presents LoRA results as a "double dissociation," but:

- We're told r = 8, q/v projections, 3 epochs. What's the training data? The paper says "native-language LoRA" but never specifies the size, domain, or construction of the fine-tuning corpus. This is a critical omission.
- There's no evaluation of whether this LoRA changes downstream task performance, perplexity, or introduces other distortions. A LoRA that reduces geometric flattening while degrading language modeling would be a pyrrhic remedy.
- The comparison between native LoRA and "English-text control LoRA" is presented as the key specificity check, but these differ along many dimensions beyond language (lexical content, domain, register).

### 7. The Probe's Orthogonality Claim Needs Scrutiny

The near-orthogonality (~84°) between the untranslatable/control probe direction and the exact-translation alignment direction is presented as a key mechanistic finding. But:

- This is a finding about a **logistic regression probe in a high-dimensional space (~4096 dims)**. Near-orthogonality in high dimensions is the *default* for random directions (the Johnson-Lindenstrauss intuition); you need to show this is meaningful relative to the null of random pairs of direction vectors in that space.
- The probe training accuracy is 1.0 in-sample (acknowledged), which means the space is easily separable — but this could reflect superficial features (word length, frequency) rather than anything culturally meaningful.
- Leave-languages-out CV accuracy of 0.832 is reported as generalizing to unseen languages, but with only ~4 words per language, each held-out "language" fold contains very few samples. The variance on this estimate is not reported.

### 8. The "English-Specific" Analysis is Based on 14 Words

The entire claim that "compression is toward a shared high-resource concept region, not English specifically" (Section 4.4) is based on **14 words**. This is used to reframe the paper's entire English-anchor framing. A finding on 14 words should not reshape the interpretation of 105.

---

## MODERATE CONCERNS

**Fame confound inadequately handled.** The paper labels the free-generation fidelity test "confounded" by word fame and dismisses it. But fame also affects the representation geometry (more training data → representations pulled toward dominant-language usage), meaning the geometric ∆L measure itself is fame-contaminated in ways the anchor-length/frequency matching only partially addresses.

**Language family imbalance.** The 28 languages skew heavily toward European families (Romance, Germanic, Celtic, Slavic). The few non-Indo-European languages (Japanese, Korean, Swahili, Yoruba, Quechua, Tagalog, Thai, Amharic, Arabic, Inuktitut) have disproportionately few words and have heterogeneous tokenizer coverage across models. Claims about generalizability across "typologically diverse" language families are not well-supported by the data distribution.

**The DBS comparison is unfair.** The paper compares against Havaldar et al.'s DBS on the paper's *own* word set, which was not designed for DBS, and on 32 Spanish emotion words. This is not a fair evaluation of DBS and shouldn't be used to claim English-anchor gap superiority.

**Concurrent work positioning.** The paper positions Jung et al. (2026) as "concurrent" and claims to extend it in four directions. But the ACL submission timeline and the arXiv date (2605.24310, i.e., May 2026) need careful scrutiny — is this truly concurrent or does it predate the submitted work?

---

## SUMMARY VERDICT

This paper has a genuinely interesting research question and some real empirical ambition, but the causal claims substantially outrun what the methodology can support. The central "causal steering" result is partial (42%), in-sample, uses a proxy behavioral readout, and relies on a single hyperparameter tuned at exactly α = 0.04. The dataset is too sparse per language for confident cross-linguistic conclusions. The encoder/decoder comparison is confounded by factors other than architecture type. The probe orthogonality result requires a high-dimensional null comparison. The LoRA training data is undescribed.

**My recommendation: Major Revision.** The paper needs (1) a proper null distribution for the orthogonality claim, (2) full disclosure of LoRA training data and downstream evaluation, (3) a held-out word set for steering, (4) the complete α sweep, (5) cross-linguistic analysis of where steering fails, and (6) a more honest framing of the 42% success rate.