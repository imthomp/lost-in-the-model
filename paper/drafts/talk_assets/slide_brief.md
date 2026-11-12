# Slide brief: "Lost in the Model?" — a negative result (30-min class feedback slot)

Make ~9 slides for a ~12-minute talk followed by ~15 minutes of discussion. Audience: classmates in a graduate interpretability/multilingual-NLP reading class who already received draft 1 of the paper. Tone: candid, curious, not apologetic. Use only the numbers below; do not invent values. The attached figure `before_after_llama31.png` goes on slide 5.

## 1. The question
- Some words resist translation: Portuguese *saudade* ≈ "longing", Danish *hygge* ≈ "coziness".
- Question: do multilingual LLMs "flatten" these toward their approximate English gloss?
- Measure: cosine distance from a word's embedding to its English gloss (d_en), per layer. Compare untranslatables to matched controls that have exact translations (e.g. Portuguese *tristeza* → "sadness").
- Gap Δ = mean d_en(untranslatables) − mean d_en(controls), per language. Δ < 0 would mean untranslatables sit *closer* to English than exact translations — "flattening".

## 2. What draft 1 claimed (and why it looked solid)
- Claim: Δ < 0 in the late "output-preparation" layers (L21–31) of multilingual decoders; e.g. Llama-3.1-8B L26 Δ = −0.040, p = 0.005; Llama-3-70B L68 Δ = −0.047, p = 0.002.
- Plus: steering along this axis switched the model's output language (0.00 → 0.42).
- Why it looked convincing: 7 models (mBERT, XLM-R, Llama-3 8B/70B, Aya, Mistral, Gemma), 105 untranslatables + 83 controls in 28 languages, matched controls, mixed models, FDR correction, ~a dozen robustness checks, causal experiments.

## 3. The bug
- To embed a word, the code looked for a single token that contained the *whole* word.
- But words split into subword pieces: *saudade* → `sa | ud | ade`. No single piece contains "saudade".
- When nothing matched, the code silently fell back to averaging *the entire sentence*.
- How often the fallback fired (native-language sentences):
  - Llama-3 / 3.1-8B: 97% of untranslatable sentences, 98% of control sentences
  - Aya: 95% / 86%
  - XLM-R: 86% / 58%
  - mBERT: 93% / 93%
- So the "word embedding" was almost always a sentence average, compared against an English word.

## 4. How it was caught
- While checking that the paper's equations were correct, I read the code that computes them, not just the rendered math.
- Key point: every robustness check ran *on top of* the same broken embeddings, so none of them could catch it. More statistics ≠ more validity when the bug is upstream.
- Fix: locate each word by its exact character position in the sentence and average exactly its own subword tokens; error out instead of falling back. Verified on all 9 tokenizers: 1,591/1,591 target words located.

## 5. Before vs. after (FIGURE)
- Show `before_after_llama31.png`.
- Takeaway: same data, same statistical test — once each word's own tokens are used, untranslatables sit *farther* from English than controls through the middle layers, and the late-layer "flattening" disappears.

## 6. Old vs. new numbers (TABLE)
| Result | Before fix | After fix |
|---|---|---|
| Llama-3.1-8B, layer 26 (headline) | Δ = −0.040, p = 0.005 | Δ = +0.019, p = 0.15 (n.s.) |
| Llama-3-70B, layer 68 | Δ = −0.047, p = 0.002 | Δ = +0.005, p = 0.60 (n.s.) |
| Middle layers | small positive (Llama-3.1 ≈ +0.03) | positive in all 7 models, mostly large (d ≈ 0.5–1.2; Llama-3.1 ≈ +0.12) |
| Robustness: significant caliper settings | 9/12 | 4/12 |
| Probe-vs-distance correlation | −0.22 | +0.20 (sign flips) |

## 7. Why the late-layer effect was empty anyway
- Compare against two reference points: English words vs. themselves (floor) and deliberately mismatched random pairs (ceiling). Llama-3.1-8B, mean d_en:

| Layer | English→itself | Exact-translation controls | Untranslatables | Random pairs |
|---|---|---|---|---|
| 1 | 0.04 | 0.74 | 0.76 | 0.73 |
| 12 | 0.09 | 0.44 | 0.55 | 0.56 |
| 30 | 0.09 | 0.61 | 0.62 | 0.62 |

- In the first and last layers, even exact translations are no closer to English than random pairs → a near-zero gap there means "no signal", not "the model merges concepts".
- Middle layers show the intuitive ordering: exact translations closer than approximate glosses.

## 8. Lessons
- Silent fallbacks are dangerous — fail loudly.
- Robustness checks share upstream assumptions; they can't catch a bug in the shared input.
- Always compare against floor and ceiling baselines.
- Read the code behind every equation in the paper.
- Bonus data bugs found while fixing this: two English anchor sentences truncated at a comma; three French sentences corrupted ("L'herbe est WORTe"); 230 template-generated control sentences that are often ungrammatical.

## 9. Questions for you (discussion)
1. Is there a paper here? E.g. "sentence pooling manufactures spurious Anglocentric effects" as a methods/negative-result paper.
2. What's the interesting question now — *why* do untranslatables stay distant through the middle layers, and why does all cross-lingual alignment vanish at the last layers?
3. What evidence would convince you of either direction?
4. Anything in the design (word list, controls, anchors) you'd change before re-running?
