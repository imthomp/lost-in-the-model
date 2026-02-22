"""
Feasibility experiment: cultural semantic flattening in mBERT.

Three sections:
  A. Layer-wise embedding extraction (shape sanity check)
  B. CSP score pilot (untranslatables vs controls vs English anchors)
  C. Linear probe: can we decode is_untranslatable from layer-12 embeddings?

Run with:
  source .venv/bin/activate
  python src/feasibility.py
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import torch
from transformers import AutoTokenizer, AutoModel

# ── Data ─────────────────────────────────────────────────────────────────────

# (word, lang_code, sentence, english_anchor, is_untranslatable)
UNTRANSLATABLES = [
    ("saudade",       "pt", "Sinto uma saudade profunda da minha terra natal.",         "longing",      True),
    ("hygge",         "da", "Vi nyder hygge ved ildstedet om vinteren.",                "coziness",     True),
    ("schadenfreude", "de", "Er empfand Schadenfreude über das Missgeschick seines Rivalen.", "gloating", True),
    ("hiraeth",       "cy", "Mae hiraeth amdano yn fy nghalon o hyd.",                  "nostalgia",    True),
    ("sisu",          "fi", "Suomalaiset ylpeilevät sisustaan vaikeina aikoina.",        "resilience",   True),
]

CONTROLS = [
    # Non-English translatable concrete nouns, matched to the same languages as
    # the untranslatables so language effects don't confound the comparison.
    ("Tisch",  "de", "Das Buch liegt auf dem Tisch.",               "table",  False),
    ("afon",   "cy", "Mae'r afon yn llifo'n araf drwy'r dyffryn.",   "river",  False),
    ("porta",  "pt", "Ele abriu a porta e entrou.",                  "door",   False),
    ("kivi",   "fi", "Hän poimi sileän kiven rannalta.",             "stone",  False),
    ("brød",   "da", "De bagte friskt brød hver morgen.",            "bread",  False),
]

# English anchor sentences (used to get anchor embeddings)
ANCHOR_SENTENCES = {
    "longing":    "She felt a deep longing for her homeland.",
    "coziness":   "The warm fire created a sense of coziness in the room.",
    "gloating":   "He could not hide his gloating at his rival's failure.",
    "nostalgia":  "A wave of nostalgia washed over her at the old photograph.",
    "resilience": "Her resilience helped her through the hardest times.",
    "table":      "She put the book on the table.",
    "river":      "The river flows slowly through the valley.",
    "door":       "He opened the door and stepped inside.",
    "stone":      "She picked up a smooth stone from the bank.",
    "bread":      "They baked fresh bread every morning.",
}

# Semantically related words within the same language, used to compute d_L.
# 3 per word (full experiment will use 5). Each entry: (related_word, sentence).
RELATED_WORDS: dict[str, list[tuple[str, str]]] = {
    # ── untranslatables ───────────────────────────────────────────────────────
    "saudade": [
        ("melancolia", "A melancolia tomou conta dele após a partida."),
        ("tristeza",   "Ela sentiu uma tristeza profunda ao partir."),
        ("perda",      "A perda deixou um vazio em seu coração."),
    ],
    "hygge": [
        ("tryghed", "Hun følte tryghed og ro i sit eget hjem."),
        ("samvær",  "Godt samvær med venner er vigtigt for velvære."),
        ("velvære", "Velvære handler om at have det godt med sig selv."),
    ],
    "schadenfreude": [
        ("Freude", "Er empfand große Freude über den Erfolg des Teams."),
        ("Neid",   "Neid ist ein weit verbreitetes menschliches Gefühl."),
        ("Häme",   "Die Häme der Zuschauer war nach der Niederlage deutlich."),
    ],
    "hiraeth": [
        ("tristwch", "Roedd tristwch mawr yn ei lygaid ar ôl ffarwelio."),
        ("atgof",    "Daeth atgof melys i'w meddwl wrth edrych ar y llun."),
        ("colled",   "Teimlai golled fawr ar ôl gadael ei gartref am byth."),
    ],
    "sisu": [
        ("rohkeus",      "Rohkeus auttoi häntä selviämään vaikeiden aikojen yli."),
        ("sinnikkyys",   "Sinnikkyys on tärkeä ominaisuus menestymiseen elämässä."),
        ("tahdonvoima",  "Hänen tahdonvoimansa yllätti kaikki tilanteen vaikeudesta huolimatta."),
    ],
    # ── controls ─────────────────────────────────────────────────────────────
    "Tisch": [
        ("Stuhl",  "Er setzte sich auf den Stuhl am Fenster und las."),
        ("Schrank","Die Bücher standen ordentlich im Schrank nebeneinander."),
        ("Bett",   "Sie legte sich erschöpft ins Bett nach einem langen Tag."),
    ],
    "afon": [
        ("llyn", "Mae'r llyn yn dawel ar fore heulog o haf."),
        ("môr",  "Mae'r môr yn ymestyn hyd at y gorwel pell."),
        ("nant", "Rhed y nant drwy'r coedwig dawel a thywyll."),
    ],
    "porta": [
        ("janela",  "Ela olhou pela janela para o jardim florido."),
        ("parede",  "A parede estava coberta de fotos antigas da família."),
        ("entrada", "A entrada da casa estava bem iluminada à noite."),
    ],
    "kivi": [
        ("puu",    "Puu kasvoi joen varrella kauniina kesäpäivänä."),
        ("hiekka", "Hiekka oli lämmintä auringon paisteessa rannikolla."),
        ("maa",    "Maa oli märkä sateen jälkeen aamulla."),
    ],
    "brød": [
        ("mad",  "Mad er en vigtig del af den danske kulturarv."),
        ("kage", "De spiste kage og drak kaffe sammen om eftermiddagen."),
        ("mel",  "Mel bruges til at bage alt slags brød og kager."),
    ],
}

ALL_WORDS = UNTRANSLATABLES + CONTROLS

MODEL_NAME = "bert-base-multilingual-cased"

# ── Helpers ───────────────────────────────────────────────────────────────────

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a / (np.linalg.norm(a) + 1e-10), b / (np.linalg.norm(b) + 1e-10)
    return float(1.0 - np.dot(a, b))


def get_token_embedding(
    model, tokenizer, sentence: str, target_word: str, device: torch.device
) -> np.ndarray:
    """
    Returns (num_layers, hidden_size) array — one vector per layer,
    averaged over sub-tokens of target_word if it appears, else over all tokens.
    """
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    # hidden_states: tuple of (num_layers+1) tensors, each (1, seq_len, hidden)
    hidden_states = outputs.hidden_states  # includes embedding layer at index 0

    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    word_lower = target_word.lower()

    # Find sub-token indices for the target word
    target_indices = [
        i for i, t in enumerate(tokens)
        if word_lower in t.lower().replace("##", "")
    ]
    if not target_indices:
        target_indices = list(range(1, len(tokens) - 1))  # fallback: all non-special

    layer_embeddings = []
    for layer_hs in hidden_states[1:]:  # skip embedding layer (index 0)
        vecs = layer_hs[0, target_indices, :].cpu().numpy()  # (n_tokens, hidden)
        layer_embeddings.append(vecs.mean(axis=0))

    return np.stack(layer_embeddings)  # (num_layers, hidden_size)


# ── Section A: Embedding extraction ──────────────────────────────────────────

def section_a(model, tokenizer, device):
    print("\n" + "=" * 60)
    print("SECTION A: Embedding extraction shape check")
    print("=" * 60)

    word, _, sentence, anchor, _ = ALL_WORDS[0]
    emb = get_token_embedding(model, tokenizer, sentence, word, device)
    print(f"  Word: '{word}'")
    print(f"  Sentence: {sentence!r}")
    print(f"  Embedding shape: {emb.shape}  (expected: (12, 768))")
    assert emb.shape == (12, 768), f"Unexpected shape: {emb.shape}"
    print("  Shape OK ✓")


# ── Section B: CSP scores ─────────────────────────────────────────────────────

def section_b(model, tokenizer, device):
    print("\n" + "=" * 60)
    print("SECTION B: CSP score pilot")
    print("=" * 60)

    # Pre-compute anchor embeddings
    anchor_embs: dict[str, np.ndarray] = {}
    for anchor, sent in ANCHOR_SENTENCES.items():
        anchor_embs[anchor] = get_token_embedding(model, tokenizer, sent, anchor, device)

    results = []
    for word, lang, sentence, anchor, is_unt in ALL_WORDS:
        word_emb = get_token_embedding(model, tokenizer, sentence, word, device)  # (12, 768)
        anc_emb  = anchor_embs[anchor]                                             # (12, 768)

        d_en_per_layer = np.array([cosine_distance(word_emb[l], anc_emb[l]) for l in range(12)])

        # d_L: mean cosine distance to within-language semantic neighbours
        rel_embs = [
            get_token_embedding(model, tokenizer, sent, rel_word, device)
            for rel_word, sent in RELATED_WORDS[word]
        ]
        d_L_per_layer = np.mean(
            [[cosine_distance(word_emb[l], rel[l]) for l in range(12)] for rel in rel_embs],
            axis=0,
        )

        # CSP: lower = more flattened toward English
        csp_per_layer = d_en_per_layer / (d_en_per_layer + d_L_per_layer + 1e-10)

        results.append({
            "word": word, "lang": lang, "is_untranslatable": is_unt,
            "d_en": d_en_per_layer,
            "d_L":  d_L_per_layer,
            "csp":  csp_per_layer,
        })

    # Print table at layers 1, 6, 12
    check_layers = [0, 5, 11]
    col = "  ".join(f"{'L'+str(l+1):>17s}" for l in check_layers)
    header = f"{'word':16s} {'lang':4s} {'type':14s}  " + col
    subhdr = " " * 36 + "  ".join(f"{'d_en':>5s} {'d_L':>5s} {'CSP':>5s}" for _ in check_layers)
    print(header)
    print(subhdr)
    print("-" * len(header))
    for r in results:
        tag = "untranslatable" if r["is_untranslatable"] else "control"
        vals = "  ".join(
            f"{r['d_en'][l]:.3f} {r['d_L'][l]:.3f} {r['csp'][l]:.3f}"
            for l in check_layers
        )
        print(f"{r['word']:16s} {r['lang']:4s} {tag:14s}  {vals}")

    return results


# ── Section C: Linear probe ───────────────────────────────────────────────────

def section_c(results):
    print("\n" + "=" * 60)
    print("SECTION C: Linear probe (is_untranslatable from CSP profile)")
    print("=" * 60)

    # CSP score across all 12 layers as features (12-dim).
    X = np.stack([r["csp"] for r in results])   # (10, 12)
    y = np.array([int(r["is_untranslatable"]) for r in results])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    loo = LeaveOneOut()
    preds = []
    for train_idx, test_idx in loo.split(X_scaled):
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_scaled[train_idx], y[train_idx])
        preds.append(clf.predict(X_scaled[test_idx])[0])

    acc = accuracy_score(y, preds)
    print(f"  LOO accuracy: {acc:.0%}  (chance = 50%)")
    if acc > 0.6:
        print("  Signal detected ✓")
    else:
        print("  Weak/no signal — may need more data or different features")

    return acc


# ── Visualisation ─────────────────────────────────────────────────────────────

def plot_results(results, out_path: str = "results/feasibility_plot.png"):
    unt = [r for r in results if r["is_untranslatable"]]
    ctrl = [r for r in results if not r["is_untranslatable"]]
    layers = list(range(1, 13))

    fig, ax = plt.subplots(figsize=(8, 4))

    for r in unt:
        ax.plot(layers, r["csp"], color="steelblue", alpha=0.5, linewidth=1.2, label=r["word"])
    for r in ctrl:
        ax.plot(layers, r["csp"], color="tomato", alpha=0.5, linewidth=1.2, linestyle="--", label=r["word"])

    # Mean lines
    ax.plot(layers, np.mean([r["csp"] for r in unt], axis=0),
            color="steelblue", linewidth=2.5, label="untranslatable mean")
    ax.plot(layers, np.mean([r["csp"] for r in ctrl], axis=0),
            color="tomato", linewidth=2.5, linestyle="--", label="control mean")

    ax.set_xlabel("Layer")
    ax.set_ylabel("CSP score  (lower = more flattened toward English)")
    ax.set_title("mBERT: CSP score by layer\n(blue=untranslatable, red=control)")
    ax.set_xticks(layers)

    # Deduplicate legend
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), fontsize=7, ncol=2, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\n  Plot saved to {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Login nodes can't access the GPU; use CPU for feasibility tests.
    # SLURM jobs will get CUDA automatically.
    device = torch.device("cpu")
    print(f"Device: {device}")

    print(f"\nLoading {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval().to(device)
    print("Model loaded.")

    section_a(model, tokenizer, device)
    results = section_b(model, tokenizer, device)
    section_c(results)
    plot_results(results)

    print("\nFeasibility run complete.")


if __name__ == "__main__":
    main()
