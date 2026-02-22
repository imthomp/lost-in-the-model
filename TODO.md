## Project Roadmap: Cultural Semantic Flattening in Multilingual LLMs

### Goal
Investigate whether multilingual models (mBERT, XLM-R) flatten untranslatable culturally-specific words toward English representations, and whether low-resource language processing internally borrows from high-resource language representations.

---

### Phase 1: Dataset Construction
- Build a CSV/JSON dataset of ~80 untranslatable words with fields: `word`, `language`, `language_code`, `resource_level` (high/mid/low), `english_anchor`, `typological_family`, `cultural_description`
- Language targets: German, Portuguese, Japanese, Danish, Russian, Spanish, Welsh, Finnish, Zulu, Georgian (and Yaghan if feasible)
- Mix well-known items (`saudade`, `hygge`, `schadenfreude`) with lesser-known ones (`hiraeth`, `sisu`, `shemomedjamo`)
- Add ~20 control words: translatable concrete nouns matched for frequency
- Source sentences (5 per word) from Wikipedia and OPUS corpora; save as separate file with `word`, `language_code`, `sentence` fields

---

### Phase 2: Embedding Extraction
- Load mBERT (`bert-base-multilingual-cased`) and XLM-R (`xlm-roberta-base`) via HuggingFace
- For each word/sentence pair, extract contextual embeddings at **every layer** (not just final)
- Save embeddings as numpy arrays indexed by `(model, word, layer, sentence_idx)`
- Also extract embeddings for English anchor words using English sentences

---

### Phase 3: Semantic Flattening Analysis (RQ1)
- For each word at each layer, compute:
  - `d_en`: cosine distance to its English anchor embedding
  - `d_L`: mean cosine distance to 5 semantically related words within the same language
  - `CSP_score = d_en / (d_en + d_L)` — lower = more flattened toward English
- Aggregate CSP scores by: language resource level, typological family, model, layer
- Run linear probing classifiers (scikit-learn logistic regression) to test whether `language_of_origin` is decodable from embeddings at each layer
- Generate heatmaps: x=layer, y=word/language, color=CSP score

---

### Phase 4: Language Borrowing Analysis (RQ2)
- Use TransformerLens to load mBERT and XLM-R
- Implement activation patching: for each untranslatable word in language L, patch in activations from the English near-equivalent run at each layer/attention head
- Measure patch effect as change in cosine distance between patched and clean runs
- Compare patch effects across:
  - Genealogically related vs. unrelated language pairs
  - High-CSP (already flattened) vs. low-CSP (preserved) words
- Generate heatmaps: x=layer, y=attention head, color=patch effect magnitude

---

### Phase 5: Analysis & Visualization
- Scatter plot: CSP score vs. language resource level
- Line plots: CSP score across layers, grouped by typological family
- Activation patching heatmaps per language pair
- Summary statistics table: mean CSP by language, model, resource level

---

### File Structure
```
project/
├── data/
│   ├── words.csv           # master word list
│   ├── sentences.csv       # 5 sentences per word
│   └── controls.csv        # translatable control words
├── embeddings/
│   └── *.npy               # saved embedding arrays
├── src/
│   ├── build_dataset.py
│   ├── extract_embeddings.py
│   ├── rq1_flattening.py
│   ├── rq2_patching.py
│   └── visualize.py
├── results/
│   └── figures/
└── README.md
```

---

### Key Dependencies
```
transformers, torch, transformer_lens,
datasets, scikit-learn, numpy, pandas,
matplotlib, seaborn, tqdm
```

---

### Notes for Claude Code
- All models must run locally (no API calls)
- mBERT and XLM-R base models only — no fine-tuning required
- Embedding extraction is the computational bottleneck; cache everything to disk
- TransformerLens may require model weight conversion for mBERT — check compatibility first and fall back to manual hook-based patching if needed
- Target languages must include at least 2 from different typological families for every comparison