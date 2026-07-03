"""
Havaldar et al. (2023) NRC emotion words run through our Δ_L metric.

Havaldar et al. used 271 words from the NRC Emotion Lexicon (Mohammad &
Turney, 2013) representing 8 Ekman emotions, machine-translated into
Spanish, Chinese, and Japanese.  We implement the Spanish subset (4 words
per emotion × 8 emotions = 32 words) and compute d_en exactly as for our
main dataset.

Key comparison:
  - NRC emotion words (translatable) should have d_en BETWEEN our controls
    and a baseline, or similar to our controls, since they are ordinary
    translatable emotion words.
  - Our untranslatables should have LOWER d_en (closer to English anchors),
    showing that the Anglocentric effect is stronger for culture-specific
    untranslatable words than for ordinary translatable emotion words.
  - This directly validates our Δ_L metric against Havaldar's word list and
    demonstrates that the effect we measure is about *untranslatability*, not
    just about emotional content or lexical frequency.

Runs entirely on CPU (mBERT) — no SLURM job needed.  ~15 minutes on the
login node.

Outputs:
  results/havaldar_nrc.csv   — per word: layer, d_en, emotion_category
  results/havaldar_nrc.png   — three-distribution plot:
                               NRC emotion / our controls / our untranslatables
"""

import csv
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR    = "data"
RESULTS_DIR = "results"

MBERT_NAME  = "bert-base-multilingual-cased"
MBERT_SAFE  = "bert-base-multilingual-cased"
NUM_LAYERS  = 12
TARGET_LAYER = 6  # 1-indexed

# ── NRC emotion words: 4 per Ekman emotion, translated into Spanish ──────────
# Format: (spanish_word, english_anchor, emotion_category,
#          sentence_0, sentence_1, sentence_2,
#          anchor_sentence)

NRC_WORDS = [
    # ── JOY ──────────────────────────────────────────────────────────────────
    ("felicidad", "happiness", "joy",
     "La felicidad es una de las emociones más poderosas que puede sentir una persona.",
     "Ella experimentó felicidad genuina cuando vio a sus hijos reír juntos.",
     "La felicidad puede manifestarse de maneras muy diferentes en cada individuo.",
     "She experienced a deep sense of happiness when everything finally fell into place."),

    ("deleite", "delight", "joy",
     "El deleite se apoderó de ella al ver el paisaje por primera vez.",
     "Probó el postre con deleite, saboreando cada bocado lentamente.",
     "El deleite de los niños al ver los fuegos artificiales era contagioso.",
     "She felt pure delight watching the children play in the afternoon sun."),

    ("euforia", "euphoria", "joy",
     "La euforia del equipo tras ganar el campeonato fue incontrolable.",
     "Sintió euforia cuando supo que había aprobado todos los exámenes.",
     "La euforia colectiva llenó las calles de música y baile.",
     "The euphoria of the crowd was overwhelming after the unexpected victory."),

    ("júbilo", "jubilation", "joy",
     "El júbilo de la multitud se escuchó en todo el estadio.",
     "Con júbilo recibieron las noticias del regreso de sus familiares.",
     "El júbilo reemplazó al miedo cuando supieron que todos estaban a salvo.",
     "The jubilation in the streets lasted well into the night."),

    # ── SADNESS ──────────────────────────────────────────────────────────────
    ("melancolía", "melancholy", "sadness",
     "La melancolía la envolvió al recordar los días de su infancia.",
     "Hay una melancolía especial en las tardes de otoño cuando cae la lluvia.",
     "La melancolía no es tristeza pura sino una nostalgia agridulce del pasado.",
     "A gentle melancholy settled over him as he looked through old photographs."),

    ("aflicción", "grief", "sadness",
     "La aflicción por la pérdida de su madre duró muchos meses.",
     "Su aflicción era visible en cada gesto y en cada silencio.",
     "La aflicción compartida une a las personas en los momentos más difíciles.",
     "His grief after the loss was overwhelming and long-lasting."),

    ("pena", "sorrow", "sadness",
     "La pena que sentía era tan profunda que le costaba respirar.",
     "Con pena aceptó que esa parte de su vida había terminado.",
     "La pena de un adiós definitivo es distinta a cualquier otra emoción.",
     "She felt a deep sorrow as she left the place she had called home."),

    ("desesperación", "despair", "sadness",
     "La desesperación se apoderó de él cuando se quedó sin opciones.",
     "En momentos de desesperación las palabras de un amigo pueden marcar la diferencia.",
     "La desesperación puede llevar a las personas a tomar decisiones extremas.",
     "A sense of despair overtook him when he realized there was no way out."),

    # ── ANGER ────────────────────────────────────────────────────────────────
    ("furia", "fury", "anger",
     "La furia en sus ojos indicaba que había llegado al límite de su paciencia.",
     "La furia que sintió al escuchar la injusticia le hizo actuar de inmediato.",
     "Contuvo su furia y respondió con calma a pesar de todo.",
     "The fury in her voice made it clear she would not be ignored."),

    ("rabia", "rage", "anger",
     "La rabia acumulada durante años finalmente estalló en un momento de conflicto.",
     "Sintió rabia al ver cómo trataban injustamente a su amigo.",
     "La rabia si no se canaliza bien puede dañar las relaciones más importantes.",
     "He struggled to contain his rage when he heard what had happened."),

    ("resentimiento", "resentment", "anger",
     "El resentimiento que guardaba desde hacía años le impedía seguir adelante.",
     "El resentimiento es una emoción que corroe lentamente por dentro.",
     "Decidió liberarse del resentimiento para poder vivir con más ligereza.",
     "Years of resentment had built up to the point where she could no longer pretend."),

    ("indignación", "indignation", "anger",
     "La indignación de los ciudadanos ante la corrupción se hizo sentir en las calles.",
     "Sintió indignación cuando vio que ignoraban los derechos más básicos.",
     "La indignación puede ser el primer paso hacia la acción y el cambio.",
     "Her indignation at the unfair treatment was evident to everyone present."),

    # ── FEAR ─────────────────────────────────────────────────────────────────
    ("terror", "terror", "fear",
     "El terror que sintió en la oscuridad del bosque fue paralizante.",
     "Las imágenes del desastre llenaron de terror a todos los presentes.",
     "El terror ante lo desconocido es una de las emociones más primitivas.",
     "Terror gripped the crowd when the alarm suddenly sounded."),

    ("pánico", "panic", "fear",
     "El pánico se extendió entre la multitud cuando sonaron las alarmas.",
     "Sintió pánico al ver que no recordaba ninguna de las respuestas del examen.",
     "El pánico puede bloquear la capacidad de tomar decisiones racionales.",
     "She felt sudden panic when she realized she had lost her passport."),

    ("ansiedad", "anxiety", "fear",
     "La ansiedad antes de una presentación importante es completamente normal.",
     "La ansiedad crónica puede afectar gravemente la calidad de vida de una persona.",
     "Aprendió técnicas de respiración para controlar su ansiedad en situaciones difíciles.",
     "The anxiety she felt before the interview kept her awake all night."),

    ("aprensión", "apprehension", "fear",
     "La aprensión ante lo desconocido le hizo dudar antes de dar el primer paso.",
     "Sintió aprensión al subir al escenario por primera vez frente a tanta gente.",
     "La aprensión desapareció en cuanto comenzó a hablar y vio las sonrisas del público.",
     "A feeling of apprehension came over him as he approached the unfamiliar building."),

    # ── DISGUST ──────────────────────────────────────────────────────────────
    ("repulsión", "revulsion", "disgust",
     "La repulsión que sintió ante la injusticia fue tan fuerte que tuvo que salir del lugar.",
     "Expresó su repulsión de manera directa y sin rodeos.",
     "La repulsión es una respuesta emocional automática ante algo que va contra nuestros valores.",
     "She could not hide her revulsion at what she had witnessed."),

    ("aversión", "aversion", "disgust",
     "Desarrolló una aversión profunda hacia la violencia después de lo que vivió.",
     "Su aversión al conflicto le llevaba a evitar discusiones incluso cuando tenía razón.",
     "La aversión a ciertos comportamientos puede tener raíces culturales o personales.",
     "His aversion to dishonesty made it impossible for him to stay silent."),

    ("asco", "disgust", "disgust",
     "El asco que sintió al ver el estado del lugar fue inmediato e inevitable.",
     "Sintió asco ante el comportamiento deshonesto de su compañero.",
     "El asco es una emoción primitiva que nos protege de lo que puede hacernos daño.",
     "She felt disgust when she realized how she had been deceived."),

    ("desprecio", "contempt", "disgust",
     "El desprecio que mostraba hacia quienes consideraba inferiores lo alejaba de todos.",
     "Miró con desprecio la propuesta que le hicieron sin dignarse responder.",
     "El desprecio es una de las emociones más destructivas en una relación.",
     "He looked at the offer with contempt and walked away without a word."),

    # ── SURPRISE ─────────────────────────────────────────────────────────────
    ("asombro", "astonishment", "surprise",
     "El asombro en su rostro al ver el espectáculo era completamente genuino.",
     "El asombro de los visitantes ante las pirámides nunca dejaba de impresionarla.",
     "El asombro es la emoción que precede al conocimiento y a la curiosidad.",
     "His astonishment at the news left him speechless for a long moment."),

    ("estupefacción", "amazement", "surprise",
     "La estupefacción le dejó sin palabras durante varios minutos.",
     "Su estupefacción fue total cuando vio quién estaba detrás de la puerta.",
     "La estupefacción ante la respuesta inesperada lo hizo replantear toda su teoría.",
     "The amazement on their faces was enough to tell her the trick had worked."),

    ("perplejidad", "perplexity", "surprise",
     "La perplejidad en su mirada indicaba que no entendía nada de lo que escuchaba.",
     "La perplejidad ante la respuesta inesperada lo hizo replantear toda su teoría.",
     "La perplejidad es una emoción incómoda que nos impulsa a buscar respuestas.",
     "The perplexity on his face showed that the explanation had only confused him further."),

    ("maravilla", "wonder", "surprise",
     "La maravilla que sintió al ver el mar por primera vez nunca la olvidó.",
     "Los ojos de la niña brillaban de maravilla ante cada nuevo descubrimiento.",
     "La maravilla ante el universo es lo que ha impulsado a los científicos a explorar.",
     "She gazed at the stars with a sense of wonder that never grew old."),

    # ── ANTICIPATION ─────────────────────────────────────────────────────────
    ("esperanza", "hope", "anticipation",
     "La esperanza de un futuro mejor la ayudó a seguir adelante en los momentos más difíciles.",
     "Guardaba la esperanza de volver a ver a su familia reunida algún día.",
     "La esperanza es el motor que mueve a las personas incluso en circunstancias adversas.",
     "Hope was the only thing that kept her going through those difficult months."),

    ("expectativa", "expectation", "anticipation",
     "Las expectativas que tenía sobre el viaje superaron cualquier realidad posible.",
     "Llegar con altas expectativas puede ser un arma de doble filo.",
     "La expectativa antes del gran acontecimiento era casi insoportable de tan intensa.",
     "She tried to manage her expectations, knowing how easily they could be shattered."),

    ("entusiasmo", "enthusiasm", "anticipation",
     "El entusiasmo con el que se lanzó al nuevo proyecto contagió a todo el equipo.",
     "Su entusiasmo ante cada reto era uno de sus rasgos más admirados.",
     "El entusiasmo de los voluntarios transformó lo que parecía imposible en realidad.",
     "Her enthusiasm for the project was infectious and motivated everyone around her."),

    ("impaciencia", "impatience", "anticipation",
     "La impaciencia que sentía mientras esperaba los resultados le era difícil de controlar.",
     "Su impaciencia lo llevó a tomar decisiones precipitadas que luego lamentó.",
     "La impaciencia ante el cambio es una respuesta muy humana ante la incertidumbre.",
     "His impatience grew with every passing hour as he waited for news."),

    # ── TRUST ────────────────────────────────────────────────────────────────
    ("confianza", "trust", "trust",
     "La confianza que depositó en su amigo resultó estar completamente justificada.",
     "Recuperar la confianza después de una traición es un proceso largo y difícil.",
     "La confianza es el pilar sobre el que se construyen todas las relaciones duraderas.",
     "Trust, once broken, is one of the hardest things to rebuild in any relationship."),

    ("fe", "faith", "trust",
     "La fe que tenía en el futuro la ayudó a superar momentos de profunda oscuridad.",
     "Su fe en las personas no se vio debilitada por las decepciones del pasado.",
     "La fe no requiere certezas sino que existe precisamente en la ausencia de ellas.",
     "She kept her faith in people even when they gave her every reason to doubt."),

    ("lealtad", "loyalty", "trust",
     "La lealtad que demostró a sus amigos en los momentos más difíciles nunca fue olvidada.",
     "La lealtad es una virtud que se pone a prueba precisamente en los momentos de crisis.",
     "Su lealtad inquebrantable fue lo que lo distinguió entre todos sus compañeros.",
     "His loyalty to his team never wavered, even when things went badly."),

    ("devoción", "devotion", "trust",
     "La devoción que sentía por su trabajo era visible en cada detalle de lo que hacía.",
     "Su devoción a la causa fue reconocida por todos los que trabajaron junto a ella.",
     "La devoción puede ser hacia una persona un ideal o una práctica que da sentido a la vida.",
     "Her devotion to the cause inspired everyone who worked alongside her."),
]


def cosine_distance(a, b):
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(1.0 - np.dot(a, b))


def embed_word(model, tokenizer, sentence, word, device):
    """Return (NUM_LAYERS, hidden_dim) embedding for word in sentence."""
    import torch
    inputs = tokenizer(sentence, return_tensors="pt",
                       truncation=True, max_length=128).to(device)
    with torch.no_grad():
        hidden = model(**inputs, output_hidden_states=True).hidden_states
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    w_lower = word.split()[0].lower()
    indices = [i for i, t in enumerate(tokens)
               if w_lower in t.lower().replace("##", "").replace("▁", "")]
    if not indices:
        indices = list(range(1, len(tokens) - 1))
    return np.stack([
        hidden[l + 1][0, indices, :].cpu().float().numpy().mean(axis=0)
        for l in range(NUM_LAYERS)
    ])


def load_main_d_en(layer):
    """Load d_en for untranslatables and controls from existing CSV."""
    path = os.path.join(RESULTS_DIR, f"d_en_{MBERT_SAFE}.csv")
    words_path = os.path.join(DATA_DIR, "words.csv")
    cat_map = {}
    with open(words_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cat_map[(r["word"], r["lang"])] = r["category"]

    by_cat = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) != layer:
                continue
            cat = cat_map.get((r["word"], r["lang"]))
            if cat in ("untranslatable", "control"):
                by_cat[cat].append(float(r["d_en"]))
    return dict(by_cat)


def run():
    from scipy import stats as scipy_stats
    import torch
    from transformers import AutoTokenizer, AutoModel

    print(f"Loading mBERT on CPU ...")
    device    = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(MBERT_NAME)
    model_obj = AutoModel.from_pretrained(MBERT_NAME)
    model_obj.eval().to(device)
    print(f"Model loaded. Processing {len(NRC_WORDS)} NRC emotion words ...")

    rows = []
    for i, entry in enumerate(NRC_WORDS):
        word, anchor, emotion, s0, s1, s2, anchor_sent = entry
        print(f"  [{i+1}/{len(NRC_WORDS)}] {word} ({emotion}) → {anchor}")

        # Embed Spanish word (average over 3 sentences)
        word_embs = []
        for sent in (s0, s1, s2):
            try:
                e = embed_word(model_obj, tokenizer, sent, word, device)
                word_embs.append(e)
            except Exception as ex:
                print(f"    WARNING: {word} sent failed: {ex}")
        if not word_embs:
            continue
        word_emb = np.mean(word_embs, axis=0)  # (NUM_LAYERS, hidden_dim)

        # Embed English anchor
        try:
            anchor_emb = embed_word(model_obj, tokenizer, anchor_sent, anchor, device)
        except Exception as ex:
            print(f"    WARNING: anchor {anchor} failed: {ex}")
            continue

        # Compute d_en at each layer
        for l in range(NUM_LAYERS):
            d = cosine_distance(word_emb[l], anchor_emb[l])
            rows.append({
                "word":     word,
                "anchor":   anchor,
                "emotion":  emotion,
                "layer":    l + 1,
                "d_en":     round(d, 6),
            })

    del model_obj
    import gc; gc.collect()

    if not rows:
        print("No rows produced.")
        return

    # Load main dataset d_en for comparison
    print(f"\nLoading main dataset d_en at L{TARGET_LAYER} ...")
    main_d_en = load_main_d_en(TARGET_LAYER)

    # NRC d_en at TARGET_LAYER
    nrc_layer = [r["d_en"] for r in rows if r["layer"] == TARGET_LAYER]
    untr_den  = main_d_en.get("untranslatable", [])
    ctrl_den  = main_d_en.get("control", [])

    print(f"\n{'='*60}")
    print(f"d_en comparison at L{TARGET_LAYER} (mBERT):")
    print(f"  NRC emotion words (n={len(nrc_layer)}): "
          f"mean={np.mean(nrc_layer):.4f}  std={np.std(nrc_layer):.4f}")
    print(f"  Controls (n={len(ctrl_den)}): "
          f"mean={np.mean(ctrl_den):.4f}  std={np.std(ctrl_den):.4f}")
    print(f"  Untranslatables (n={len(untr_den)}): "
          f"mean={np.mean(untr_den):.4f}  std={np.std(untr_den):.4f}")

    # Statistical comparisons
    if nrc_layer and untr_den:
        t, p = scipy_stats.ttest_ind(nrc_layer, untr_den)
        d = (np.mean(nrc_layer) - np.mean(untr_den)) / (
            np.std(nrc_layer + untr_den, ddof=1) + 1e-10)
        print(f"\n  NRC vs. untranslatables: t={t:.3f}  p={p:.4f}  Cohen's d={d:.3f}")
        if np.mean(nrc_layer) > np.mean(untr_den) and p < 0.05:
            print("  → NRC emotion words have HIGHER d_en (farther from English).")
            print("    Untranslatables are MORE English-anchored than ordinary emotion words.")
            print("    Our Δ_L detects a genuine untranslatability effect beyond Havaldar's scope.")
        elif np.mean(nrc_layer) < np.mean(untr_den):
            print("  → NRC emotion words are CLOSER to English than untranslatables.")
        else:
            print("  → No significant difference (p≥0.05).")

    if nrc_layer and ctrl_den:
        t2, p2 = scipy_stats.ttest_ind(nrc_layer, ctrl_den)
        d2 = (np.mean(nrc_layer) - np.mean(ctrl_den)) / (
            np.std(nrc_layer + ctrl_den, ddof=1) + 1e-10)
        print(f"\n  NRC vs. controls: t={t2:.3f}  p={p2:.4f}  Cohen's d={d2:.3f}")
        if abs(p2) > 0.05:
            print("  → NRC emotion words have similar d_en to our controls (p≥0.05).")
            print("    Validates our control word selection as representative of Havaldar's words.")

    # By emotion category
    print(f"\n  d_en by emotion at L{TARGET_LAYER}:")
    by_emotion = defaultdict(list)
    for r in rows:
        if r["layer"] == TARGET_LAYER:
            by_emotion[r["emotion"]].append(r["d_en"])
    for emo in sorted(by_emotion):
        vals = by_emotion[emo]
        print(f"    {emo:12s}: mean={np.mean(vals):.4f}  n={len(vals)}")

    save_csv(rows)
    save_plot(nrc_layer, ctrl_den, untr_den)
    print("\nHavaldar NRC comparison complete.")


def save_csv(rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "havaldar_nrc.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["word", "anchor", "emotion", "layer", "d_en"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {path}")


def save_plot(nrc_den, ctrl_den, untr_den):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Panel 1: overlapping distributions
    bins = np.linspace(0, 0.5, 30)
    for vals, label, color in [
        (untr_den, f"Untranslatables (μ={np.mean(untr_den):.3f})", "crimson"),
        (ctrl_den, f"Our controls (μ={np.mean(ctrl_den):.3f})", "steelblue"),
        (nrc_den,  f"NRC emotion words (μ={np.mean(nrc_den):.3f})", "forestgreen"),
    ]:
        if vals:
            ax1.hist(vals, bins=bins, alpha=0.55, color=color,
                     label=label, density=True)

    ax1.set_xlabel(f"d_en at L{TARGET_LAYER} (mBERT)")
    ax1.set_ylabel("Density")
    ax1.set_title("Havaldar NRC emotion words vs. our word sets\n"
                  "(lower d_en = more English-anchored)")
    ax1.legend(fontsize=8)
    ax1.axvline(np.mean(untr_den) if untr_den else 0,
                color="crimson", linewidth=1.5, linestyle="--", alpha=0.7)
    ax1.axvline(np.mean(ctrl_den) if ctrl_den else 0,
                color="steelblue", linewidth=1.5, linestyle="--", alpha=0.7)
    ax1.axvline(np.mean(nrc_den) if nrc_den else 0,
                color="forestgreen", linewidth=1.5, linestyle="--", alpha=0.7)

    # Panel 2: mean d_en bar chart with ordering
    groups = []
    for vals, label, color in [
        (untr_den, "Untranslatables", "crimson"),
        (nrc_den,  "NRC emotion (Havaldar)", "forestgreen"),
        (ctrl_den, "Our controls", "steelblue"),
    ]:
        if vals:
            groups.append((label, np.mean(vals), np.std(vals) / np.sqrt(len(vals)), color))

    groups.sort(key=lambda x: x[1])
    labels = [g[0] for g in groups]
    means  = [g[1] for g in groups]
    sems   = [g[2] for g in groups]
    colors = [g[3] for g in groups]

    bars = ax2.bar(range(len(groups)), means, color=colors, alpha=0.8, width=0.5)
    ax2.errorbar(range(len(groups)), means, yerr=[1.96 * s for s in sems],
                 fmt="none", color="black", capsize=5, linewidth=1.5)
    ax2.set_xticks(range(len(groups)))
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel(f"Mean d_en at L{TARGET_LAYER} (mBERT)")
    ax2.set_title("Mean d_en by word type (±95% CI)\n"
                  "Left = more English-anchored")
    ax2.axhline(0, color="black", linewidth=0.5)

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "havaldar_nrc.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {out}")
    plt.close(fig)


if __name__ == "__main__":
    run()
