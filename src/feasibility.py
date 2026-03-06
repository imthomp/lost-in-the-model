"""
Feasibility v3: cultural semantic flattening in mBERT.

Core question: is saudade closer to (or farther from) "longing"
than tristeza is from "sadness"?

Controls are now translatable emotional/abstract words in the same language
and same semantic domain as the untranslatables. d_L is dropped entirely.
Metric: d_en — cosine distance to English anchor, averaged over 3 sentences.

Delta = mean_d_en(untranslatables) - mean_d_en(controls) within each language.
  < 0 → untranslatables are CLOSER to English  (flattening)
  > 0 → untranslatables are FARTHER from English (gap preserved)

Run with:
  source .venv/bin/activate
  python src/feasibility.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
import torch
from transformers import AutoTokenizer, AutoModel

# ── Data ─────────────────────────────────────────────────────────────────────
#
# Each entry: (word, lang_code, [sentence1, sentence2, sentence3], english_anchor, is_untranslatable)

UNTRANSLATABLES = [
    ("saudade", "pt", [
        "Sinto uma saudade profunda da minha terra natal.",
        "A saudade de casa tornou-se insuportável durante a longa viagem.",
        "Ela canta músicas de saudade para lembrar os tempos passados.",
    ], "longing", True),

    ("desenrascanço", "pt", [
        "O desenrascanço é uma habilidade tipicamente portuguesa de resolver problemas.",
        "Ele usou o desenrascanço para consertar o carro com materiais improvisados.",
        "O povo português é conhecido pelo seu desenrascanço em situações difíceis.",
    ], "improvisation", True),

    ("hygge", "da", [
        "Vi nyder hygge ved ildstedet om vinteren.",
        "Hygge er en vigtig del af den danske livsstil.",
        "De to venner skabte hygge med varm kakao og stearinlys.",
    ], "coziness", True),

    ("janteloven", "da", [
        "Janteloven handler om ikke at tro, at man er bedre end andre.",
        "Janteloven er stadig en del af den danske mentalitet i dag.",
        "Hun forsøgte at bryde janteloven ved at fejre sin succes åbent.",
    ], "egalitarianism", True),

    ("schadenfreude", "de", [
        "Er empfand Schadenfreude über das Missgeschick seines Rivalen.",
        "Die Schadenfreude war ihm ins Gesicht geschrieben.",
        "Schadenfreude ist ein weit verbreitetes menschliches Gefühl.",
    ], "gloating", True),

    ("Sehnsucht", "de", [
        "Sie spürte eine tiefe Sehnsucht nach etwas, das sie nicht benennen konnte.",
        "Seine Musik war voller Sehnsucht und unerfüllter Träume.",
        "Die Sehnsucht nach einem anderen Leben ließ sie nicht schlafen.",
    ], "yearning", True),

    ("hiraeth", "cy", [
        "Mae hiraeth amdano yn fy nghalon o hyd.",
        "Teimlai hiraeth dwys am ei blentyndod hapus.",
        "Mae hiraeth yn gysylltiedig â hiraethu am gartref.",
    ], "nostalgia", True),

    ("hwyl", "cy", [
        "Roedd hwyl arbennig yn yr ystafell pan ddaeth y band i chwarae.",
        "Mae hwyl yn rhan bwysig o'r diwylliant Cymraeg.",
        "Teimlai'r gynulleidfa yr hwyl yn ystod y gyngerdd.",
    ], "enthusiasm", True),

    ("sisu", "fi", [
        "Suomalaiset ylpeilevät sisustaan vaikeina aikoina.",
        "Hän osoitti sisu kamppaillessaan vakavan sairauden kanssa.",
        "Sisu auttoi heitä selviämään talvisodasta.",
    ], "resilience", True),

    ("talkoot", "fi", [
        "Naapurit kokoontuivat talkoisiin rakentamaan uuden aidan.",
        "Talkoot ovat vanha suomalainen perinne, jossa yhteisö työskentelee yhdessä.",
        "Syystalkoot pidettiin ennen sadonkorjuuta kylässä.",
    ], "cooperation", True),

    ("cafuné", "pt", [
        "Ela fazia cafuné no cabelo dele enquanto ele dormia.",
        "O cafuné é um gesto de carinho muito comum no Brasil.",
        "Ele sentiu o cafuné dela e relaxou completamente.",
    ], "tenderness", True),

    ("arbejdsglæde", "da", [
        "Arbejdsglæde er en af de vigtigste faktorer for trivsel på arbejdspladsen.",
        "Hun følte stor arbejdsglæde i sit nye job.",
        "Arbejdsglæde er svær at oversætte direkte til andre sprog.",
    ], "satisfaction", True),

    ("Weltschmerz", "de", [
        "Der Weltschmerz überkam ihn, wenn er die Nachrichten las.",
        "Sie trug einen tiefen Weltschmerz in sich, den sie kaum verbergen konnte.",
        "Weltschmerz ist ein Gefühl der Enttäuschung über den Zustand der Welt.",
    ], "melancholy", True),

    ("cwtch", "cy", [
        "Rhoddodd hi gwtch iddo pan oedd e'n drist.",
        "Mae cwtch yn air Cymraeg am le clyd a diogel.",
        "Roedd y plant yn mwynhau eu cwtch yn y sofa.",
    ], "comfort", True),

    ("myötähäpeä", "fi", [
        "Hän tunsi myötähäpeää katsoessaan ystävänsä noloa virhettä.",
        "Myötähäpeä on tunne joka syntyy kun näkee toisen ihmisen nolostumisen.",
        "Television katsominen aiheutti hänelle syvää myötähäpeää.",
    ], "embarrassment", True),

    # ── French ───────────────────────────────────────────────────────────────
    ("dépaysement", "fr", [
        "Le dépaysement qu'elle ressentait en arrivant à Tokyo était à la fois troublant et exaltant.",
        "Ce voyage lui a apporté un profond dépaysement dont elle avait besoin.",
        "Le dépaysement total l'aidait à oublier ses problèmes quotidiens.",
    ], "disorientation", True),

    ("retrouvailles", "fr", [
        "Les retrouvailles avec sa famille après cinq ans d'absence l'ont émue aux larmes.",
        "Leurs retrouvailles furent chaleureuses et pleines d'émotion.",
        "Ces retrouvailles tant attendues ont comblé le vide de leur séparation.",
    ], "reunion", True),

    ("émerveillement", "fr", [
        "L'émerveillement des enfants devant les étoiles était touchant à voir.",
        "Elle regardait le coucher de soleil avec un émerveillement sincère.",
        "Son émerveillement face au monde ne l'avait jamais quittée.",
    ], "wonder", True),

    # ── Spanish ──────────────────────────────────────────────────────────────
    ("madrugada", "es", [
        "En la madrugada, las calles de la ciudad quedaban completamente en silencio.",
        "Despertó a las tres de la madrugada con el corazón acelerado.",
        "La madrugada es el momento más solitario y misterioso del día.",
    ], "predawn", True),

    ("duende", "es", [
        "El cantaor flamenco actuó con un duende que erizó la piel a todos los presentes.",
        "Ese pintor tiene un duende especial que hace que su obra sea única.",
        "El duende es esa chispa misteriosa que convierte el arte en algo mágico.",
    ], "inspiration", True),

    ("sobremesa", "es", [
        "La sobremesa se alargó horas mientras la familia compartía anécdotas y risas.",
        "En España, la sobremesa es una parte esencial de la cultura del almuerzo.",
        "Disfrutaron de una larga sobremesa charlando sobre la vida y los recuerdos.",
    ], "togetherness", True),
]

# Controls: translatable emotional/abstract words, same language and semantic
# domain as the untranslatables, with exact English translations.
CONTROLS = [
    ("tristeza", "pt", [
        "Ela sentiu uma tristeza profunda ao partir.",
        "A tristeza tomou conta dele depois da perda.",
        "Havia uma tristeza nos seus olhos que não conseguia esconder.",
    ], "sadness", False),

    ("alegria", "pt", [
        "A alegria das crianças encheu a sala de luz.",
        "Ele não conseguia esconder a alegria ao ver os amigos.",
        "A alegria de viver é uma coisa contagiante.",
    ], "joy", False),

    ("glæde", "da", [
        "Hendes glæde var tydelig for alle i rummet.",
        "Glæde er en grundlæggende menneskelig følelse.",
        "Han følte stor glæde over at se sin familie igen.",
    ], "joy", False),

    ("vrede", "da", [
        "Hans vrede var vanskelig at skjule for de andre.",
        "Vreden forsvandt langsomt, da han tog en dyb indånding.",
        "Vrede kan føre til overilede beslutninger.",
    ], "anger", False),

    ("Wut", "de", [
        "Seine Wut war kaum zu bändigen.",
        "Die Wut des Publikums war deutlich spürbar.",
        "Wut kann zu unüberlegten Entscheidungen führen.",
    ], "anger", False),

    ("Einsamkeit", "de", [
        "Die Einsamkeit in der großen Stadt war schwer zu ertragen.",
        "Er fühlte eine tiefe Einsamkeit, obwohl er von Menschen umgeben war.",
        "Einsamkeit ist ein weit verbreitetes Gefühl in der modernen Gesellschaft.",
    ], "loneliness", False),

    ("tristwch", "cy", [
        "Roedd tristwch mawr yn ei lygaid ar ôl ffarwelio.",
        "Teimlai tristwch dwys am ei ffrind agos.",
        "Roedd tristwch yr achlysur yn amlwg i bawb.",
    ], "sadness", False),

    ("llawenydd", "cy", [
        "Roedd llawenydd mawr yn yr ystafell pan gyrhaeddodd y newyddion da.",
        "Mae llawenydd yn un o'r teimladau mwyaf cyffredin.",
        "Teimlai llawenydd pur wrth weld ei blant yn chwarae.",
    ], "joy", False),

    ("ilo", "fi", [
        "Lapsen ilo tarttui kaikkiin läsnäolijoihin.",
        "Ilo on yksi tärkeimmistä inhimillisistä tunteista.",
        "Hän tunsi syvää iloa nähdessään vanhempansa.",
    ], "joy", False),

    ("viha", "fi", [
        "Hänen vihansa oli vaikea piilottaa.",
        "Viha voi johtaa harkitsemattomiin tekoihin.",
        "Viha ja rakkaus ovat molemmat vahvoja tunteita.",
    ], "anger", False),

    ("medo", "pt", [
        "Ela sentiu medo quando ouviu um barulho estranho.",
        "O medo é uma resposta natural ao perigo.",
        "Havia medo nos olhos das crianças durante a tempestade.",
    ], "fear", False),

    ("frygt", "da", [
        "Frygten for det ukendte holdt ham tilbage.",
        "Hun følte frygt, da lyset pludselig gik ud.",
        "Frygt er en grundlæggende menneskelig reaktion.",
    ], "fear", False),

    ("Trauer", "de", [
        "Die Trauer um den Verlust war kaum zu ertragen.",
        "Seine Trauer war deutlich in seinem Gesicht zu lesen.",
        "Trauer ist eine natürliche Reaktion auf den Verlust eines geliebten Menschen.",
    ], "grief", False),

    ("ofn", "cy", [
        "Roedd ofn mawr arni pan glywodd y sŵn.",
        "Mae ofn yn ymateb naturiol i berygl.",
        "Teimlai ofn wrth gerdded adref yn y tywyllwch.",
    ], "fear", False),

    ("pelko", "fi", [
        "Pelko valtasi hänet pimeässä metsässä.",
        "Pelko on luonnollinen reaktio vaaraan.",
        "Hänen pelkonsa oli selvästi nähtävissä kasvoiltaan.",
    ], "fear", False),

    # ── French controls ───────────────────────────────────────────────────────
    ("tristesse", "fr", [
        "La tristesse dans ses yeux était difficile à ignorer.",
        "Il ressentait une profonde tristesse après la perte de son ami.",
        "La tristesse peut parfois nous aider à grandir.",
    ], "sadness", False),

    ("joie", "fr", [
        "La joie des enfants en voyant la neige était contagieuse.",
        "Elle ne pouvait pas cacher sa joie en apprenant la bonne nouvelle.",
        "La joie est une des émotions humaines les plus universelles.",
    ], "joy", False),

    ("peur", "fr", [
        "La peur s'empara d'elle quand elle entendit un bruit dans le couloir.",
        "La peur est une réaction naturelle face au danger.",
        "Il ressentait une peur intense à l'idée de parler en public.",
    ], "fear", False),

    # ── Spanish controls ──────────────────────────────────────────────────────
    ("pena", "es", [
        "Sentía una gran pena al despedirse de sus amigos de infancia.",
        "La pena en su rostro era evidente para todos.",
        "La pena de perder a un ser querido nunca desaparece del todo.",
    ], "sorrow", False),

    ("alegría", "es", [
        "La alegría de los niños al ver los regalos era contagiosa.",
        "No podía ocultar su alegría al recibir la noticia.",
        "La alegría es una de las emociones más poderosas del ser humano.",
    ], "joy", False),

    ("miedo", "es", [
        "El miedo la paralizó cuando oyó un ruido extraño en la oscuridad.",
        "El miedo es una respuesta natural ante el peligro.",
        "Su miedo a las alturas le impedía disfrutar de los paisajes.",
    ], "fear", False),
]

# Random baseline: source words deliberately mismatched to unrelated English
# anchors. Sets a ceiling — "what does d_en look like with no relationship?"
# Structure: (word, lang, [sentences], unrelated_english_anchor)
RANDOM_BASELINE = [
    ("chuva",  "pt", ["A chuva caiu o dia todo.",
                      "Ele ficou molhado na chuva.",
                      "A chuva estava muito forte esta manhã."],          "democracy"),
    ("hund",   "da", ["Hunden løb glad gennem parken.",
                      "Hun gik tur med sin hund om morgenen.",
                      "Hunden gjøede højt ved synet af katten."],         "mathematics"),
    ("Stuhl",  "de", ["Er setzte sich auf den Stuhl am Fenster.",
                      "Der Stuhl stand neben dem alten Tisch.",
                      "Sie kaufte einen neuen Stuhl für das Büro."],      "geography"),
    ("llaw",   "cy", ["Rhoddodd hi ei llaw allan i'w gyffwrdd.",
                      "Mae ei llaw yn oer yn y gaeaf.",
                      "Estynnodd ei llaw i'r plentyn bach."],             "architecture"),
    ("kala",   "fi", ["Hän pyytää kalaa järvessä kesäisin.",
                      "Kala oli tuore ja erittäin maukas.",
                      "Lapsi näki kalan uivan vedessä."],                 "electricity"),
    ("arbre",  "fr", ["L'arbre centenaire dominait la place du village.",
                      "Elle s'assit sous l'arbre pour lire son livre.",
                      "Les feuilles de l'arbre tombaient doucement en automne."],  "capitalism"),
    ("perro",  "es", ["El perro corrió feliz por el parque durante la tarde.",
                      "Su perro la esperaba cada día a la puerta de casa.",
                      "El perro ladró fuerte al ver al cartero llegar."],           "bicycle"),
]

ANCHOR_SENTENCES = {
    # untranslatable anchors
    "longing":       "She felt a deep longing for her homeland.",
    "improvisation": "She relied on improvisation to solve the unexpected problem.",
    "coziness":      "The warm fire created a sense of coziness in the room.",
    "egalitarianism":"Egalitarianism is a core value in many Scandinavian cultures.",
    "gloating":      "He could not hide his gloating at his rival's failure.",
    "yearning":      "She felt a deep yearning for something she could not name.",
    "nostalgia":     "A wave of nostalgia washed over her at the old photograph.",
    "enthusiasm":    "She threw herself into the project with great enthusiasm.",
    "resilience":    "Her resilience helped her through the hardest times.",
    "cooperation":   "Their cooperation made the difficult task much easier.",
    # control anchors — exact translations
    "sadness":       "She felt a deep sadness after the loss.",
    "joy":           "The joy she felt was indescribable.",
    "anger":         "His anger was difficult to hide.",
    "loneliness":    "He felt a deep loneliness despite being surrounded by people.",
    "fear":          "She felt sudden fear when the lights went out.",
    "grief":         "His grief after the loss was overwhelming.",
    # new untranslatable anchors
    "tenderness":    "She touched his hand with great tenderness.",
    "satisfaction":  "He felt deep satisfaction after completing the project.",
    "melancholy":    "A sense of melancholy settled over her in the autumn.",
    "comfort":       "She found great comfort in the familiar surroundings.",
    "embarrassment": "He felt deep embarrassment at his mistake.",
    "disorientation":"The disorientation of arriving in a foreign city was overwhelming.",
    "reunion":       "The reunion of old friends filled the room with warmth and laughter.",
    "wonder":        "She looked at the night sky with a sense of childlike wonder.",
    "predawn":       "In the predawn hours, the streets were completely empty and still.",
    "inspiration":   "The music filled her with a sudden burst of inspiration.",
    "togetherness":  "The long meal was filled with a deep sense of togetherness.",
    "sorrow":        "His sorrow after the loss was visible to everyone around him.",
    # random baseline anchors (unrelated to their source words)
    "democracy":     "Democracy requires active participation from its citizens.",
    "mathematics":   "Mathematics is the language of the universe.",
    "geography":     "Geography shapes the culture and economy of a region.",
    "architecture":  "The architecture of the building reflected centuries of history.",
    "electricity":   "Electricity transformed the way people lived and worked.",
    "bicycle":       "She rode her bicycle to work every morning.",
    "capitalism":    "Capitalism relies on market competition to allocate resources.",
}

ALL_WORDS = UNTRANSLATABLES + CONTROLS
# RANDOM_BASELINE processed separately — not included in delta computation
MODEL_NAME = "bert-base-multilingual-cased"

# ── Helpers ───────────────────────────────────────────────────────────────────

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(1.0 - np.dot(a, b))


def _embed_in_context(model, tokenizer, sentence: str, target_word: str,
                      device: torch.device) -> np.ndarray:
    """(num_layers, hidden_size) — target word embedding in one sentence."""
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    hidden_states = outputs.hidden_states
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    word_lower = target_word.lower()
    target_indices = [i for i, t in enumerate(tokens)
                      if word_lower in t.lower().replace("##", "")]
    if not target_indices:
        target_indices = list(range(1, len(tokens) - 1))
    return np.stack([
        hidden_states[l + 1][0, target_indices, :].cpu().numpy().mean(axis=0)
        for l in range(12)
    ])  # (12, 768)


def get_word_embedding(model, tokenizer, sentences: list[str], target_word: str,
                       device: torch.device) -> np.ndarray:
    """(num_layers, hidden_size) — mean embedding across all sentences."""
    return np.mean(
        [_embed_in_context(model, tokenizer, s, target_word, device) for s in sentences],
        axis=0,
    )


# ── Section A: Shape check ────────────────────────────────────────────────────

def section_a(model, tokenizer, device):
    print("\n" + "=" * 60)
    print("SECTION A: Embedding extraction shape check")
    print("=" * 60)
    word, _, sentences, _, _ = ALL_WORDS[0]
    emb = get_word_embedding(model, tokenizer, sentences, word, device)
    print(f"  Word: '{word}'  ({len(sentences)} sentences averaged)")
    print(f"  Embedding shape: {emb.shape}  (expected: (12, 768))")
    assert emb.shape == (12, 768)
    print("  Shape OK ✓")


# ── Section B: d_en by layer ──────────────────────────────────────────────────

def section_b(model, tokenizer, device):
    print("\n" + "=" * 60)
    print("SECTION B: d_en by layer")
    print("Metric: cosine distance to English anchor, averaged over 3 sentences")
    print("=" * 60)

    anchor_embs = {
        anchor: _embed_in_context(model, tokenizer, sent, anchor, device)
        for anchor, sent in ANCHOR_SENTENCES.items()
    }

    results = []
    for word, lang, sentences, anchor, is_unt in ALL_WORDS:
        word_emb = get_word_embedding(model, tokenizer, sentences, word, device)
        anc_emb  = anchor_embs[anchor]
        d_en = np.array([cosine_distance(word_emb[l], anc_emb[l]) for l in range(12)])
        results.append({"word": word, "lang": lang, "anchor": anchor,
                         "is_untranslatable": is_unt, "is_baseline": False, "d_en": d_en})

    # Also run the random baseline (mismatched pairs)
    baseline_results = []
    for word, lang, sentences, anchor in RANDOM_BASELINE:
        word_emb = get_word_embedding(model, tokenizer, sentences, word, device)
        anc_emb  = anchor_embs[anchor]
        d_en = np.array([cosine_distance(word_emb[l], anc_emb[l]) for l in range(12)])
        baseline_results.append({"word": word, "lang": lang, "anchor": anchor,
                                  "is_untranslatable": None, "is_baseline": True, "d_en": d_en})

    check = [0, 5, 11]
    header = f"{'word':18s} {'lang':4s} {'anchor':16s} {'type':14s}  " + \
             "  ".join(f"L{l+1:02d}" for l in check)
    print(header)
    print("-" * len(header))
    for r in results:
        tag = "untranslatable" if r["is_untranslatable"] else "control"
        vals = "  ".join(f"{r['d_en'][l]:.3f}" for l in check)
        print(f"{r['word']:18s} {r['lang']:4s} {r['anchor']:16s} {tag:14s}  {vals}")

    print("\n  Random baseline (mismatched pairs):")
    for r in baseline_results:
        vals = "  ".join(f"{r['d_en'][l]:.3f}" for l in check)
        print(f"  {r['word']:16s} → {r['anchor']:16s}  {vals}")

    return results, baseline_results


# ── Section C: Within-language d_en delta ─────────────────────────────────────

def section_c(results, baseline_results):
    print("\n" + "=" * 60)
    print("SECTION C: Within-language d_en delta  (unt − ctrl)")
    print("  < 0 → untranslatables CLOSER to English (flattening)")
    print("  > 0 → untranslatables FARTHER from English (gap preserved)")
    print("=" * 60)

    by_lang: dict = defaultdict(lambda: {"unt": [], "ctrl": []})
    for r in results:
        key = "unt" if r["is_untranslatable"] else "ctrl"
        by_lang[r["lang"]][key].append(r["d_en"])

    check = [0, 5, 11]
    header = f"{'lang':5s}  " + "  ".join(f"{'Δ L'+str(l+1):>7s}" for l in check) + \
             "  layers w/ Δ<0"
    print(header)
    print("-" * (len(header) + 10))

    lang_deltas = {}
    for lang in sorted(by_lang):
        g = by_lang[lang]
        if not g["unt"] or not g["ctrl"]:
            continue
        delta = np.mean(g["unt"], axis=0) - np.mean(g["ctrl"], axis=0)
        lang_deltas[lang] = delta
        neg = [str(i + 1) for i in range(12) if delta[i] < 0]
        vals = "  ".join(f"{delta[l]:+.3f}" for l in check)
        print(f"{lang:5s}  {vals}  [{', '.join(neg) if neg else 'none'}]")

    n_neg = sum(1 for d in lang_deltas.values() if d[5] < 0)
    print(f"\n  Languages with Δ<0 at L6: {n_neg}/{len(lang_deltas)}  "
          f"(flattening hypothesis predicts all {len(lang_deltas)})")

    baseline_mean = np.mean([r["d_en"] for r in baseline_results], axis=0)
    check = [0, 5, 11]
    vals = "  ".join(f"{baseline_mean[l]:.3f}" for l in check)
    print(f"\n  Random baseline mean d_en (ceiling):  {vals}  "
          f"(layers L1, L6, L12)")

    return lang_deltas, baseline_mean


# ── Plots ─────────────────────────────────────────────────────────────────────

LANG_COLORS = {"pt": "#e6194b", "da": "#3cb44b", "de": "#4363d8",
               "cy": "#f58231", "fi": "#911eb4",
               "fr": "#00b4d8", "es": "#ff69b4"}


def plot_results(results, lang_deltas: dict, baseline_mean: np.ndarray,
                 out_path: str = "results/feasibility_plot.png"):
    from matplotlib.lines import Line2D
    layers = list(range(1, 13))
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(9, 8))

    # ── top: per-language mean d_en by layer ────────────────────────────────
    by_lang_type: dict = defaultdict(lambda: {"unt": [], "ctrl": []})
    for r in results:
        key = "unt" if r["is_untranslatable"] else "ctrl"
        by_lang_type[r["lang"]][key].append(r["d_en"])

    for lang in sorted(by_lang_type):
        color = LANG_COLORS[lang]
        g = by_lang_type[lang]
        if g["unt"]:
            ax_top.plot(layers, np.mean(g["unt"], axis=0), color=color,
                        linestyle="-", linewidth=1.8, label=lang)
        if g["ctrl"]:
            ax_top.plot(layers, np.mean(g["ctrl"], axis=0), color=color,
                        linestyle="--", linewidth=1.8)

    # Random baseline as gray dashed reference
    ax_top.plot(layers, baseline_mean, color="gray", linestyle=":", linewidth=1.4,
                label="random\nbaseline", zorder=0)

    lang_leg = ax_top.legend(title="language", fontsize=8, loc="upper left",
                              bbox_to_anchor=(1.01, 1), borderaxespad=0)
    ax_top.add_artist(lang_leg)
    ax_top.legend(
        handles=[Line2D([0], [0], color="gray", ls="-",   label="untranslatable"),
                 Line2D([0], [0], color="gray", ls="--",  label="control"),
                 Line2D([0], [0], color="gray", ls=":",   label="random baseline")],
        fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 0.4), borderaxespad=0,
    )
    ax_top.set_ylabel("d_en  (cosine distance to English anchor)")
    ax_top.set_title("d_en by layer\ncolor = language,  solid = untranslatable,  dashed = control",
                     fontsize=10)
    ax_top.set_xticks(layers)
    ax_top.set_xticklabels([])

    # ── bottom: within-language delta ────────────────────────────────────────
    for lang, delta in sorted(lang_deltas.items()):
        ax_bot.plot(layers, delta, color=LANG_COLORS.get(lang, "gray"),
                    linewidth=1.8, marker="o", markersize=3.5, label=lang)

    ax_bot.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ymin = min(d.min() for d in lang_deltas.values())
    ax_bot.fill_between(layers, ymin, 0, alpha=0.05, color="steelblue")
    ax_bot.text(0.98, 0.04, "← untranslatables closer to English",
                transform=ax_bot.transAxes, ha="right", va="bottom",
                fontsize=7.5, color="steelblue", style="italic")
    ax_bot.legend(fontsize=8, loc="upper left",
                  bbox_to_anchor=(1.01, 1), borderaxespad=0)
    ax_bot.set_xlabel("Layer")
    ax_bot.set_ylabel("Δ d_en  (unt − ctrl)")
    ax_bot.set_title("Within-language d_en delta by layer", fontsize=10)
    ax_bot.set_xticks(layers)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Plot saved to {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cpu")  # GPU unavailable on login node; SLURM jobs use CUDA
    print(f"Device: {device}")
    print(f"\nLoading {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval().to(device)
    print("Model loaded.\n")

    section_a(model, tokenizer, device)
    results, baseline_results = section_b(model, tokenizer, device)
    lang_deltas, baseline_mean = section_c(results, baseline_results)

    print("\nGenerating plots ...")
    plot_results(results, lang_deltas, baseline_mean)

    print("\nFeasibility v3 complete.")


if __name__ == "__main__":
    main()
