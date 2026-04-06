"""
Build data/words.csv, data/sentences.csv, and data/anchor_sentences.csv
from inline data. Run once to generate the CSV dataset files.

Usage:
    python src/build_dataset.py
"""

import csv
import os

# ── Data structures ───────────────────────────────────────────────────────────
# WORDS: (word, lang, anchor, category, mbert_ok)
#   category: untranslatable | control | cultural_noun | english_control | random_baseline
#   mbert_ok: 0 = XLM-R only (ja/ko/am have tokenization issues in mBERT)
#
# SENTENCES: (word, lang, sent_idx, sentence)
#   3 sentences per word in the word's native language
#
# ANCHOR_SENTENCES: {anchor_word: english_sentence}

WORDS = [
    # ── Portuguese untranslatables ────────────────────────────────────────────
    ("saudade",       "pt", "longing",       "untranslatable", 1),
    ("desenrascanço", "pt", "improvisation", "untranslatable", 1),
    ("cafuné",        "pt", "tenderness",    "untranslatable", 1),

    # ── Danish untranslatables ────────────────────────────────────────────────
    ("hygge",         "da", "coziness",      "untranslatable", 1),
    ("janteloven",    "da", "egalitarianism","untranslatable", 1),
    ("arbejdsglæde",  "da", "satisfaction",  "untranslatable", 1),
    ("pyt",           "da", "acceptance",    "untranslatable", 1),

    # ── German untranslatables ────────────────────────────────────────────────
    ("schadenfreude", "de", "gloating",      "untranslatable", 1),
    ("Sehnsucht",     "de", "yearning",      "untranslatable", 1),
    ("Weltschmerz",   "de", "melancholy",    "untranslatable", 1),
    ("Heimat",        "de", "belonging",     "untranslatable", 1),
    ("Gemüt",         "de", "warmth",        "untranslatable", 1),

    # ── Welsh untranslatables ─────────────────────────────────────────────────
    ("hiraeth",       "cy", "nostalgia",     "untranslatable", 1),
    ("hwyl",          "cy", "enthusiasm",    "untranslatable", 1),
    ("cwtch",         "cy", "comfort",       "untranslatable", 1),
    ("cynefin",       "cy", "familiarity",   "untranslatable", 1),

    # ── Finnish untranslatables ───────────────────────────────────────────────
    ("sisu",          "fi", "resilience",    "untranslatable", 1),
    ("talkoot",       "fi", "cooperation",   "untranslatable", 1),
    ("myötähäpeä",    "fi", "embarrassment", "untranslatable", 1),
    ("kalsarikännit", "fi", "solitude",      "untranslatable", 1),

    # ── French untranslatables ────────────────────────────────────────────────
    ("dépaysement",   "fr", "disorientation","untranslatable", 1),
    ("retrouvailles", "fr", "reunion",       "untranslatable", 1),
    ("émerveillement","fr", "wonder",        "untranslatable", 1),
    ("flâner",        "fr", "wandering",     "untranslatable", 1),

    # ── Spanish untranslatables ───────────────────────────────────────────────
    ("madrugada",        "es", "predawn",       "untranslatable", 1),
    ("duende",           "es", "inspiration",   "untranslatable", 1),
    ("sobremesa",        "es", "togetherness",  "untranslatable", 1),
    ("vergüenza ajena",  "es", "shame",         "untranslatable", 1),

    # ── Dutch untranslatables ─────────────────────────────────────────────────
    ("gezelligheid", "nl", "conviviality",  "untranslatable", 1),
    ("uitwaaien",    "nl", "refreshment",   "untranslatable", 1),
    ("voorpret",     "nl", "anticipation",  "untranslatable", 1),

    # ── Norwegian untranslatables ─────────────────────────────────────────────
    ("friluftsliv",  "no", "wilderness",    "untranslatable", 1),
    ("dugnad",       "no", "community",     "untranslatable", 1),
    ("utepils",      "no", "leisure",       "untranslatable", 1),

    # ── Italian untranslatables ───────────────────────────────────────────────
    ("sprezzatura",  "it", "grace",         "untranslatable", 1),
    ("abbiocco",     "it", "drowsiness",    "untranslatable", 1),
    ("passeggiata",  "it", "promenade",     "untranslatable", 1),

    # ── Russian untranslatables ───────────────────────────────────────────────
    ("тоска",        "ru", "anguish",       "untranslatable", 1),
    ("душа",         "ru", "spirit",        "untranslatable", 1),
    ("простор",      "ru", "vastness",      "untranslatable", 1),

    # ── Japanese untranslatables (XLM-R only) ─────────────────────────────────
    ("わびさび",      "ja", "imperfection",  "untranslatable", 0),
    ("物の哀れ",      "ja", "bittersweetness","untranslatable",0),
    ("生き甲斐",      "ja", "purpose",       "untranslatable", 0),
    ("甘え",          "ja", "dependence",    "untranslatable", 0),

    # ── Korean untranslatables (XLM-R only) ───────────────────────────────────
    ("한",            "ko", "grief",         "untranslatable", 0),
    ("눈치",          "ko", "awareness",     "untranslatable", 0),
    ("정",            "ko", "attachment",    "untranslatable", 0),

    # ── Turkish untranslatables ───────────────────────────────────────────────
    ("hüzün",        "tr", "melancholy",    "untranslatable", 1),
    ("kader",        "tr", "destiny",       "untranslatable", 1),
    ("keyif",        "tr", "contentment",   "untranslatable", 1),

    # ── Portuguese controls ───────────────────────────────────────────────────
    ("tristeza",     "pt", "sadness",       "control", 1),
    ("alegria",      "pt", "joy",           "control", 1),
    ("medo",         "pt", "fear",          "control", 1),

    # ── Danish controls ───────────────────────────────────────────────────────
    ("glæde",        "da", "joy",           "control", 1),
    ("vrede",        "da", "anger",         "control", 1),
    ("frygt",        "da", "fear",          "control", 1),
    ("ensomhed",     "da", "loneliness",    "control", 1),

    # ── German controls ───────────────────────────────────────────────────────
    ("Wut",          "de", "anger",         "control", 1),
    ("Einsamkeit",   "de", "loneliness",    "control", 1),
    ("Trauer",       "de", "grief",         "control", 1),
    ("Freude",       "de", "joy",           "control", 1),
    ("Angst",        "de", "anxiety",       "control", 1),

    # ── Welsh controls ────────────────────────────────────────────────────────
    ("tristwch",     "cy", "sadness",       "control", 1),
    ("llawenydd",    "cy", "joy",           "control", 1),
    ("ofn",          "cy", "fear",          "control", 1),
    ("cariad",       "cy", "love",          "control", 1),

    # ── Finnish controls ──────────────────────────────────────────────────────
    ("ilo",          "fi", "joy",           "control", 1),
    ("viha",         "fi", "anger",         "control", 1),
    ("pelko",        "fi", "fear",          "control", 1),
    ("yksinäisyys",  "fi", "loneliness",    "control", 1),

    # ── French controls ───────────────────────────────────────────────────────
    ("tristesse",    "fr", "sadness",       "control", 1),
    ("joie",         "fr", "joy",           "control", 1),
    ("peur",         "fr", "fear",          "control", 1),
    ("colère",       "fr", "anger",         "control", 1),

    # ── Spanish controls ──────────────────────────────────────────────────────
    ("pena",         "es", "sorrow",        "control", 1),
    ("alegría",      "es", "joy",           "control", 1),
    ("miedo",        "es", "fear",          "control", 1),
    ("soledad",      "es", "loneliness",    "control", 1),

    # ── Dutch controls ────────────────────────────────────────────────────────
    ("vreugde",      "nl", "joy",           "control", 1),
    ("verdriet",     "nl", "sadness",       "control", 1),
    ("angst",        "nl", "anxiety",       "control", 1),

    # ── Norwegian controls ────────────────────────────────────────────────────
    ("glede",        "no", "joy",           "control", 1),
    ("sorg",         "no", "sadness",       "control", 1),
    ("frykt",        "no", "fear",          "control", 1),

    # ── Italian controls ──────────────────────────────────────────────────────
    ("gioia",        "it", "joy",           "control", 1),
    ("tristezza",    "it", "sadness",       "control", 1),
    ("paura",        "it", "fear",          "control", 1),

    # ── Russian controls ──────────────────────────────────────────────────────
    ("радость",      "ru", "joy",           "control", 1),
    ("грусть",       "ru", "sadness",       "control", 1),
    ("страх",        "ru", "fear",          "control", 1),

    # ── Japanese controls (XLM-R only) ────────────────────────────────────────
    ("喜び",          "ja", "joy",           "control", 0),
    ("悲しみ",        "ja", "sadness",       "control", 0),
    ("恐怖",          "ja", "fear",          "control", 0),
    ("孤独",          "ja", "loneliness",    "control", 0),

    # ── Korean controls (XLM-R only) ──────────────────────────────────────────
    ("기쁨",          "ko", "joy",           "control", 0),
    ("슬픔",          "ko", "sadness",       "control", 0),
    ("두려움",        "ko", "fear",          "control", 0),

    # ── Turkish controls ──────────────────────────────────────────────────────
    ("sevinç",       "tr", "joy",           "control", 1),
    ("üzüntü",       "tr", "sadness",       "control", 1),
    ("korku",        "tr", "fear",          "control", 1),

    # ── Cultural nouns (food / material culture) ──────────────────────────────
    ("injera",       "am", "bread",         "cultural_noun", 0),
    ("brigadeiro",   "pt", "sweet",         "cultural_noun", 1),
    ("stroopwafel",  "nl", "pastry",        "cultural_noun", 1),
    ("mole",         "es", "sauce",         "cultural_noun", 1),
    ("lefse",        "no", "flatbread",     "cultural_noun", 1),
    ("feijoada",     "pt", "stew",          "cultural_noun", 1),
    ("baklava",      "tr", "pastry",        "cultural_noun", 1),
    ("kimchi",       "ko", "fermented",     "cultural_noun", 0),

    # ── English controls (boundary condition: d_en ≈ 0) ──────────────────────
    ("longing",      "en", "longing",       "english_control", 1),
    ("sadness",      "en", "sadness",       "english_control", 1),
    ("joy",          "en", "joy",           "english_control", 1),
    ("fear",         "en", "fear",          "english_control", 1),
    ("coziness",     "en", "coziness",      "english_control", 1),
    ("nostalgia",    "en", "nostalgia",     "english_control", 1),
    ("melancholy",   "en", "melancholy",    "english_control", 1),
    ("resilience",   "en", "resilience",    "english_control", 1),

    # ── Random baseline (deliberately mismatched: ceiling ≈ 0.69 at L6) ──────
    ("chuva",        "pt", "democracy",     "random_baseline", 1),
    ("hund",         "da", "mathematics",   "random_baseline", 1),
    ("Stuhl",        "de", "geography",     "random_baseline", 1),
    ("llaw",         "cy", "architecture",  "random_baseline", 1),
    ("kala",         "fi", "electricity",   "random_baseline", 1),
    ("arbre",        "fr", "capitalism",    "random_baseline", 1),
    ("perro",        "es", "bicycle",       "random_baseline", 1),
    ("tafel",        "nl", "philosophy",    "random_baseline", 1),
]

SENTENCES = [
    # ── Portuguese untranslatables ────────────────────────────────────────────
    ("saudade", "pt", 0, "Sinto uma saudade profunda da minha terra natal."),
    ("saudade", "pt", 1, "A saudade de casa tornou-se insuportável durante a longa viagem."),
    ("saudade", "pt", 2, "Ela canta músicas de saudade para lembrar os tempos passados."),

    ("desenrascanço", "pt", 0, "O desenrascanço é uma habilidade tipicamente portuguesa de resolver problemas."),
    ("desenrascanço", "pt", 1, "Ele usou o desenrascanço para consertar o carro com materiais improvisados."),
    ("desenrascanço", "pt", 2, "O povo português é conhecido pelo seu desenrascanço em situações difíceis."),

    ("cafuné", "pt", 0, "Ela fazia cafuné no cabelo dele enquanto ele dormia."),
    ("cafuné", "pt", 1, "O cafuné é um gesto de carinho muito comum no Brasil."),
    ("cafuné", "pt", 2, "Ele sentiu o cafuné dela e relaxou completamente."),

    # ── Danish untranslatables ────────────────────────────────────────────────
    ("hygge", "da", 0, "Vi nyder hygge ved ildstedet om vinteren."),
    ("hygge", "da", 1, "Hygge er en vigtig del af den danske livsstil."),
    ("hygge", "da", 2, "De to venner skabte hygge med varm kakao og stearinlys."),

    ("janteloven", "da", 0, "Janteloven handler om ikke at tro, at man er bedre end andre."),
    ("janteloven", "da", 1, "Janteloven er stadig en del af den danske mentalitet i dag."),
    ("janteloven", "da", 2, "Hun forsøgte at bryde janteloven ved at fejre sin succes åbent."),

    ("arbejdsglæde", "da", 0, "Arbejdsglæde er en af de vigtigste faktorer for trivsel på arbejdspladsen."),
    ("arbejdsglæde", "da", 1, "Hun følte stor arbejdsglæde i sit nye job."),
    ("arbejdsglæde", "da", 2, "Arbejdsglæde er svær at oversætte direkte til andre sprog."),

    ("pyt", "da", 0, "Øv, det regnede på festdagen, men pyt, det gør det af og til."),
    ("pyt", "da", 1, "Han lærte at sige pyt til de små daglige irritationer."),
    ("pyt", "da", 2, "Pyt er den danske måde at acceptere det, man ikke kan ændre."),

    # ── German untranslatables ────────────────────────────────────────────────
    ("schadenfreude", "de", 0, "Er empfand Schadenfreude über das Missgeschick seines Rivalen."),
    ("schadenfreude", "de", 1, "Die Schadenfreude war ihm ins Gesicht geschrieben."),
    ("schadenfreude", "de", 2, "Schadenfreude ist ein weit verbreitetes menschliches Gefühl."),

    ("Sehnsucht", "de", 0, "Sie spürte eine tiefe Sehnsucht nach etwas, das sie nicht benennen konnte."),
    ("Sehnsucht", "de", 1, "Seine Musik war voller Sehnsucht und unerfüllter Träume."),
    ("Sehnsucht", "de", 2, "Die Sehnsucht nach einem anderen Leben ließ sie nicht schlafen."),

    ("Weltschmerz", "de", 0, "Der Weltschmerz überkam ihn, wenn er die Nachrichten las."),
    ("Weltschmerz", "de", 1, "Sie trug einen tiefen Weltschmerz in sich, den sie kaum verbergen konnte."),
    ("Weltschmerz", "de", 2, "Weltschmerz ist ein Gefühl der Enttäuschung über den Zustand der Welt."),

    ("Heimat", "de", 0, "Er suchte nach einer neuen Heimat in der Fremde, fand sie aber nie."),
    ("Heimat", "de", 1, "Heimat ist nicht nur ein Ort, sondern ein Gefühl der Zugehörigkeit."),
    ("Heimat", "de", 2, "Nach Jahren im Ausland vermisste sie ihre Heimat mehr denn je."),

    ("Gemüt", "de", 0, "Sie hatte ein offenes Gemüt und freute sich über die kleinen Dinge des Lebens."),
    ("Gemüt", "de", 1, "Sein ruhiges Gemüt half ihm, auch in schwierigen Situationen besonnen zu bleiben."),
    ("Gemüt", "de", 2, "Das Gemüt der alten Frau strahlte eine tiefe innere Wärme aus."),

    # ── Welsh untranslatables ─────────────────────────────────────────────────
    ("hiraeth", "cy", 0, "Mae hiraeth amdano yn fy nghalon o hyd."),
    ("hiraeth", "cy", 1, "Teimlai hiraeth dwys am ei blentyndod hapus."),
    ("hiraeth", "cy", 2, "Mae hiraeth yn gysylltiedig â hiraethu am gartref."),

    ("hwyl", "cy", 0, "Roedd hwyl arbennig yn yr ystafell pan ddaeth y band i chwarae."),
    ("hwyl", "cy", 1, "Mae hwyl yn rhan bwysig o'r diwylliant Cymraeg."),
    ("hwyl", "cy", 2, "Teimlai'r gynulleidfa yr hwyl yn ystod y gyngerdd."),

    ("cwtch", "cy", 0, "Rhoddodd hi gwtch iddo pan oedd e'n drist."),
    ("cwtch", "cy", 1, "Mae cwtch yn air Cymraeg am le clyd a diogel."),
    ("cwtch", "cy", 2, "Roedd y plant yn mwynhau eu cwtch yn y sofa."),

    ("cynefin", "cy", 0, "Mae'r cynefin hwn yn rhan annatod o'i hunaniaeth fel Cymro."),
    ("cynefin", "cy", 1, "Teimlodd gysylltiad dwfn â'r cynefin lle magwyd ef."),
    ("cynefin", "cy", 2, "Mae cynefin yn fwy na lle — mae'n ffordd o fod yn y byd."),

    # ── Finnish untranslatables ───────────────────────────────────────────────
    ("sisu", "fi", 0, "Suomalaiset ylpeilevät sisustaan vaikeina aikoina."),
    ("sisu", "fi", 1, "Hän osoitti sisu kamppaillessaan vakavan sairauden kanssa."),
    ("sisu", "fi", 2, "Sisu auttoi heitä selviämään talvisodasta."),

    ("talkoot", "fi", 0, "Naapurit kokoontuivat talkoisiin rakentamaan uuden aidan."),
    ("talkoot", "fi", 1, "Talkoot ovat vanha suomalainen perinne, jossa yhteisö työskentelee yhdessä."),
    ("talkoot", "fi", 2, "Syystalkoot pidettiin ennen sadonkorjuuta kylässä."),

    ("myötähäpeä", "fi", 0, "Hän tunsi myötähäpeää katsoessaan ystävänsä noloa virhettä."),
    ("myötähäpeä", "fi", 1, "Myötähäpeä on tunne joka syntyy kun näkee toisen ihmisen nolostumisen."),
    ("myötähäpeä", "fi", 2, "Television katsominen aiheutti hänelle syvää myötähäpeää."),

    ("kalsarikännit", "fi", 0, "Hän vietti perjantai-illan kalsarikänneissä, täysin tyytyväisenä kotona."),
    ("kalsarikännit", "fi", 1, "Kalsarikännit tarkoittaa juomista kotona alushousut jalassa ilman aikeita lähteä ulos."),
    ("kalsarikännit", "fi", 2, "Joskus kalsarikännit on juuri se mitä tarvitsee pitkän viikon jälkeen."),

    # ── French untranslatables ────────────────────────────────────────────────
    ("dépaysement", "fr", 0, "Le dépaysement qu'elle ressentait en arrivant à Tokyo était à la fois troublant et exaltant."),
    ("dépaysement", "fr", 1, "Ce voyage lui a apporté un profond dépaysement dont elle avait besoin."),
    ("dépaysement", "fr", 2, "Le dépaysement total l'aidait à oublier ses problèmes quotidiens."),

    ("retrouvailles", "fr", 0, "Les retrouvailles avec sa famille après cinq ans d'absence l'ont émue aux larmes."),
    ("retrouvailles", "fr", 1, "Leurs retrouvailles furent chaleureuses et pleines d'émotion."),
    ("retrouvailles", "fr", 2, "Ces retrouvailles tant attendues ont comblé le vide de leur séparation."),

    ("émerveillement", "fr", 0, "L'émerveillement des enfants devant les étoiles était touchant à voir."),
    ("émerveillement", "fr", 1, "Elle regardait le coucher de soleil avec un émerveillement sincère."),
    ("émerveillement", "fr", 2, "Son émerveillement face au monde ne l'avait jamais quittée."),

    ("flâner", "fr", 0, "Il aimait flâner dans les ruelles de Paris sans but précis, heure après heure."),
    ("flâner", "fr", 1, "Flâner dans la ville est une façon de la découvrir vraiment."),
    ("flâner", "fr", 2, "Elle flânait le long de la Seine, s'arrêtant ici et là pour observer les passants."),

    # ── Spanish untranslatables ───────────────────────────────────────────────
    ("madrugada", "es", 0, "En la madrugada, las calles de la ciudad quedaban completamente en silencio."),
    ("madrugada", "es", 1, "Despertó a las tres de la madrugada con el corazón acelerado."),
    ("madrugada", "es", 2, "La madrugada es el momento más solitario y misterioso del día."),

    ("duende", "es", 0, "El cantaor flamenco actuó con un duende que erizó la piel a todos los presentes."),
    ("duende", "es", 1, "Ese pintor tiene un duende especial que hace que su obra sea única."),
    ("duende", "es", 2, "El duende es esa chispa misteriosa que convierte el arte en algo mágico."),

    ("sobremesa", "es", 0, "La sobremesa se alargó horas mientras la familia compartía anécdotas y risas."),
    ("sobremesa", "es", 1, "En España, la sobremesa es una parte esencial de la cultura del almuerzo."),
    ("sobremesa", "es", 2, "Disfrutaron de una larga sobremesa charlando sobre la vida y los recuerdos."),

    ("vergüenza ajena", "es", 0, "Sentí vergüenza ajena al ver cómo él intentaba hablar francés sin saberlo."),
    ("vergüenza ajena", "es", 1, "La vergüenza ajena que sintió al ver ese discurso fue insoportable."),
    ("vergüenza ajena", "es", 2, "La vergüenza ajena es cuando sientes el bochorno de otro como si fuera tuyo."),

    # ── Dutch untranslatables ─────────────────────────────────────────────────
    ("gezelligheid", "nl", 0, "De avond was vol gezelligheid met goede vrienden en warme thee bij het vuur."),
    ("gezelligheid", "nl", 1, "Gezelligheid is moeilijk te vertalen, maar je voelt het meteen als je het ervaart."),
    ("gezelligheid", "nl", 2, "Het café straalde een bijzondere gezelligheid uit die iedereen blij maakte."),

    ("uitwaaien", "nl", 0, "Ze ging uitwaaien aan de kust om haar gedachten te ordenen na een zware week."),
    ("uitwaaien", "nl", 1, "Uitwaaien in de frisse buitenlucht geeft een gevoel van vrijheid en helderheid."),
    ("uitwaaien", "nl", 2, "Na het argument ging hij uitwaaien in het park om zijn hoofd leeg te maken."),

    ("voorpret", "nl", 0, "De voorpret begon al weken voor de vakantie met het uitzoeken van activiteiten."),
    ("voorpret", "nl", 1, "Kinderen zijn meesters in voorpret — Sinterklaas begint voor hen in september al."),
    ("voorpret", "nl", 2, "De voorpret van het concert was bijna net zo leuk als het concert zelf."),

    # ── Norwegian untranslatables ─────────────────────────────────────────────
    ("friluftsliv", "no", 0, "Friluftsliv er en viktig del av den norske kulturen og identiteten."),
    ("friluftsliv", "no", 1, "Familien praktiserte friluftsliv gjennom alle årstider, uansett vær."),
    ("friluftsliv", "no", 2, "Friluftsliv handler ikke bare om aktivitet, men om en dyp forbindelse med naturen."),

    ("dugnad", "no", 0, "Hele nabolaget møtte opp til dugnad for å rydde og pynte parken til våren."),
    ("dugnad", "no", 1, "Dugnad er en norsk tradisjon der folk jobber frivillig sammen for fellesskapet."),
    ("dugnad", "no", 2, "Uten dugnaden hadde det vært umulig å vedlikeholde det felles uteområdet."),

    ("utepils", "no", 0, "Den første utepilsen om våren er noe helt spesielt etter en lang vinter."),
    ("utepils", "no", 1, "De satte seg utenfor kaféen og nøt en utepils i den første vårsolens varme."),
    ("utepils", "no", 2, "Utepils på terrassen med venner er en av sommerens store gleder i Norge."),

    # ── Italian untranslatables ───────────────────────────────────────────────
    ("sprezzatura", "it", 0, "La sua sprezzatura nel vestire la rendeva irresistibilmente elegante senza sforzo."),
    ("sprezzatura", "it", 1, "La vera sprezzatura consiste nel far sembrare naturale ciò che richiede grande abilità."),
    ("sprezzatura", "it", 2, "Il Rinascimento italiano celebrava la sprezzatura come virtù suprema del cortigiano."),

    ("abbiocco", "it", 0, "Dopo il pranzo della domenica, l'abbiocco era inevitabile e dolcissimo."),
    ("abbiocco", "it", 1, "L'abbiocco pomeridiano è una tradizione italiana difficile da resistere."),
    ("abbiocco", "it", 2, "Si lasciò vincere dall'abbiocco sul divano mentre la famiglia chiacchierava."),

    ("passeggiata", "it", 0, "La passeggiata serale è un rito sacro per gli italiani del Sud."),
    ("passeggiata", "it", 1, "Tutta la famiglia si riuniva per la passeggiata domenicale lungo il lungomare."),
    ("passeggiata", "it", 2, "La passeggiata non è solo camminare: è un momento di vita sociale condivisa."),

    # ── Russian untranslatables ───────────────────────────────────────────────
    ("тоска", "ru", 0, "Непонятная тоска охватила его в этот зимний вечер без всякой причины."),
    ("тоска", "ru", 1, "В её глазах была тоска по чему-то давно утраченному и невозвратному."),
    ("тоска", "ru", 2, "Тоска — это особое русское чувство, которое невозможно точно перевести."),

    ("душа", "ru", 0, "В русской душе всегда есть место для страдания и безграничной радости."),
    ("душа", "ru", 1, "Он пел с такой открытой душой, что зал замер в тишине."),
    ("душа", "ru", 2, "Широкая русская душа не знает границ ни в горе, ни в веселье."),

    ("простор", "ru", 0, "Бескрайний простор степи завораживал путешественника своей величественностью."),
    ("простор", "ru", 1, "Он ощутил простор и свободу, выйдя на берег широкой реки."),
    ("простор", "ru", 2, "Русский простор — это не просто пространство, это состояние духа."),

    # ── Japanese untranslatables ──────────────────────────────────────────────
    ("わびさび", "ja", 0, "この古い茶碗のわびさびが、見る人の心を静かに落ち着かせる。"),
    ("わびさび", "ja", 1, "日本の美意識であるわびさびは、不完全さの中に美しさを見出す。"),
    ("わびさび", "ja", 2, "枯れた庭のわびさびには、時間の流れと自然の力が感じられる。"),

    ("物の哀れ", "ja", 0, "桜が散るときに、日本人は物の哀れという深い感情を覚える。"),
    ("物の哀れ", "ja", 1, "源氏物語には物の哀れの美学が随所に表れている。"),
    ("物の哀れ", "ja", 2, "夕暮れ時の光の中に、彼女は物の哀れを感じずにはいられなかった。"),

    ("生き甲斐", "ja", 0, "彼女の生き甲斐は、子供たちに音楽を教えることだった。"),
    ("生き甲斐", "ja", 1, "定年後も生き甲斐を見つけることが、健康で幸せな老後の秘訣だ。"),
    ("生き甲斐", "ja", 2, "人はそれぞれ異なる生き甲斐を持ち、それが人生の原動力となる。"),

    ("甘え", "ja", 0, "子供の甘えは親との信頼関係の表れであり、健全な発達に不可欠だ。"),
    ("甘え", "ja", 1, "彼の甘えが時に周囲の人々を困らせることがあった。"),
    ("甘え", "ja", 2, "日本社会では甘えは時に許容され、人間関係を円滑にする役割を果たす。"),

    # ── Korean untranslatables ────────────────────────────────────────────────
    ("한", "ko", 0, "이 민요에는 우리 민족의 한이 깊이 담겨 있다."),
    ("한", "ko", 1, "그녀의 노래에서 수백 년의 한이 느껴졌다."),
    ("한", "ko", 2, "한은 단순한 슬픔이 아니라 오랜 억압과 고통이 쌓인 감정이다."),

    ("눈치", "ko", 0, "그녀는 눈치가 빠르고 분위기를 금방 파악한다."),
    ("눈치", "ko", 1, "한국 사회에서 눈치는 중요한 사회적 능력으로 여겨진다."),
    ("눈치", "ko", 2, "그는 눈치 없이 적절하지 않은 순간에 농담을 던졌다."),

    ("정", "ko", 0, "오랜 시간이 지나면서 두 사람 사이에 깊은 정이 들었다."),
    ("정", "ko", 1, "정이 들면 헤어지기가 더욱 힘들어진다."),
    ("정", "ko", 2, "한국 사람들은 정을 나누며 강한 공동체 의식을 형성한다."),

    # ── Turkish untranslatables ───────────────────────────────────────────────
    ("hüzün", "tr", 0, "İstanbul'un eski mahallelerinde derin bir hüzün vardır sanki."),
    ("hüzün", "tr", 1, "Orhan Pamuk, İstanbul'un ruhunu hüzün kavramıyla açıklar."),
    ("hüzün", "tr", 2, "Bu hüzün bireysel değil, şehrin ve toplumun ortak bir duygusudur."),

    ("kader", "tr", 0, "O, kaderini kabullenerek, şikâyet etmeden yaşamaya çalıştı."),
    ("kader", "tr", 1, "Kaderin önünde boyun eğmek kimi zaman bir güç göstergesidir."),
    ("kader", "tr", 2, "İki yabancının aynı trende karşılaşması onlara kader gibi geldi."),

    ("keyif", "tr", 0, "Arkadaşlarıyla çay içerek keyifli bir öğleden sonra geçirdi."),
    ("keyif", "tr", 1, "Keyif, Türk kültüründe günlük hayatın vazgeçilmez bir parçasıdır."),
    ("keyif", "tr", 2, "Bahçede oturup kuşları izlemek ona derin bir keyif veriyordu."),

    # ── Portuguese controls ───────────────────────────────────────────────────
    ("tristeza", "pt", 0, "Ela sentiu uma tristeza profunda ao partir."),
    ("tristeza", "pt", 1, "A tristeza tomou conta dele depois da perda."),
    ("tristeza", "pt", 2, "Havia uma tristeza nos seus olhos que não conseguia esconder."),

    ("alegria", "pt", 0, "A alegria das crianças encheu a sala de luz."),
    ("alegria", "pt", 1, "Ele não conseguia esconder a alegria ao ver os amigos."),
    ("alegria", "pt", 2, "A alegria de viver é uma coisa contagiante."),

    ("medo", "pt", 0, "Ela sentiu medo quando ouviu um barulho estranho."),
    ("medo", "pt", 1, "O medo é uma resposta natural ao perigo."),
    ("medo", "pt", 2, "Havia medo nos olhos das crianças durante a tempestade."),

    # ── Danish controls ───────────────────────────────────────────────────────
    ("glæde", "da", 0, "Hendes glæde var tydelig for alle i rummet."),
    ("glæde", "da", 1, "Glæde er en grundlæggende menneskelig følelse."),
    ("glæde", "da", 2, "Han følte stor glæde over at se sin familie igen."),

    ("vrede", "da", 0, "Hans vrede var vanskelig at skjule for de andre."),
    ("vrede", "da", 1, "Vreden forsvandt langsomt, da han tog en dyb indånding."),
    ("vrede", "da", 2, "Vrede kan føre til overilede beslutninger."),

    ("frygt", "da", 0, "Frygten for det ukendte holdt ham tilbage."),
    ("frygt", "da", 1, "Hun følte frygt, da lyset pludselig gik ud."),
    ("frygt", "da", 2, "Frygt er en grundlæggende menneskelig reaktion."),

    ("ensomhed", "da", 0, "Ensomheden i storbyen kan være sværere at bære end ensomhed på landet."),
    ("ensomhed", "da", 1, "Han følte dyb ensomhed, selvom han var omgivet af mange mennesker."),
    ("ensomhed", "da", 2, "Ensomhed er en af de mest udbredte følelser i det moderne samfund."),

    # ── German controls ───────────────────────────────────────────────────────
    ("Wut", "de", 0, "Seine Wut war kaum zu bändigen."),
    ("Wut", "de", 1, "Die Wut des Publikums war deutlich spürbar."),
    ("Wut", "de", 2, "Wut kann zu unüberlegten Entscheidungen führen."),

    ("Einsamkeit", "de", 0, "Die Einsamkeit in der großen Stadt war schwer zu ertragen."),
    ("Einsamkeit", "de", 1, "Er fühlte eine tiefe Einsamkeit, obwohl er von Menschen umgeben war."),
    ("Einsamkeit", "de", 2, "Einsamkeit ist ein weit verbreitetes Gefühl in der modernen Gesellschaft."),

    ("Trauer", "de", 0, "Die Trauer um den Verlust war kaum zu ertragen."),
    ("Trauer", "de", 1, "Seine Trauer war deutlich in seinem Gesicht zu lesen."),
    ("Trauer", "de", 2, "Trauer ist eine natürliche Reaktion auf den Verlust eines geliebten Menschen."),

    ("Freude", "de", 0, "Die Freude der Kinder beim Spielen war ansteckend."),
    ("Freude", "de", 1, "Er konnte seine Freude über die gute Nachricht nicht verbergen."),
    ("Freude", "de", 2, "Freude ist eines der grundlegendsten menschlichen Gefühle."),

    ("Angst", "de", 0, "Die Angst vor dem Unbekannten hielt sie davon ab, das Risiko einzugehen."),
    ("Angst", "de", 1, "Seine Angst vor Menschenmassen wurde mit der Zeit immer stärker."),
    ("Angst", "de", 2, "Angst ist eine natürliche Reaktion auf bedrohliche Situationen."),

    # ── Welsh controls ────────────────────────────────────────────────────────
    ("tristwch", "cy", 0, "Roedd tristwch mawr yn ei lygaid ar ôl ffarwelio."),
    ("tristwch", "cy", 1, "Teimlai tristwch dwys am ei ffrind agos."),
    ("tristwch", "cy", 2, "Roedd tristwch yr achlysur yn amlwg i bawb."),

    ("llawenydd", "cy", 0, "Roedd llawenydd mawr yn yr ystafell pan gyrhaeddodd y newyddion da."),
    ("llawenydd", "cy", 1, "Mae llawenydd yn un o'r teimladau mwyaf cyffredin."),
    ("llawenydd", "cy", 2, "Teimlai llawenydd pur wrth weld ei blant yn chwarae."),

    ("ofn", "cy", 0, "Roedd ofn mawr arni pan glywodd y sŵn."),
    ("ofn", "cy", 1, "Mae ofn yn ymateb naturiol i berygl."),
    ("ofn", "cy", 2, "Teimlai ofn wrth gerdded adref yn y tywyllwch."),

    ("cariad", "cy", 0, "Roedd y cariad rhwng y ddau yn amlwg i bawb oedd yn eu hadnabod."),
    ("cariad", "cy", 1, "Mae cariad yn un o'r emosiynau cryfaf y gall person ei brofi."),
    ("cariad", "cy", 2, "Teimlai cariad dwfn at ei theulu a'i ffrindiau agos."),

    # ── Finnish controls ──────────────────────────────────────────────────────
    ("ilo", "fi", 0, "Lapsen ilo tarttui kaikkiin läsnäolijoihin."),
    ("ilo", "fi", 1, "Ilo on yksi tärkeimmistä inhimillisistä tunteista."),
    ("ilo", "fi", 2, "Hän tunsi syvää iloa nähdessään vanhempansa."),

    ("viha", "fi", 0, "Hänen vihansa oli vaikea piilottaa."),
    ("viha", "fi", 1, "Viha voi johtaa harkitsemattomiin tekoihin."),
    ("viha", "fi", 2, "Viha ja rakkaus ovat molemmat vahvoja tunteita."),

    ("pelko", "fi", 0, "Pelko valtasi hänet pimeässä metsässä."),
    ("pelko", "fi", 1, "Pelko on luonnollinen reaktio vaaraan."),
    ("pelko", "fi", 2, "Hänen pelkonsa oli selvästi nähtävissä kasvoiltaan."),

    ("yksinäisyys", "fi", 0, "Yksinäisyys kaupungissa voi olla vaikea kantaa."),
    ("yksinäisyys", "fi", 1, "Hän tunsi syvää yksinäisyyttä, vaikka ympärillä oli paljon ihmisiä."),
    ("yksinäisyys", "fi", 2, "Yksinäisyys on yksi aikamme suurimmista ongelmista."),

    # ── French controls ───────────────────────────────────────────────────────
    ("tristesse", "fr", 0, "La tristesse dans ses yeux était difficile à ignorer."),
    ("tristesse", "fr", 1, "Il ressentait une profonde tristesse après la perte de son ami."),
    ("tristesse", "fr", 2, "La tristesse peut parfois nous aider à grandir."),

    ("joie", "fr", 0, "La joie des enfants en voyant la neige était contagieuse."),
    ("joie", "fr", 1, "Elle ne pouvait pas cacher sa joie en apprenant la bonne nouvelle."),
    ("joie", "fr", 2, "La joie est une des émotions humaines les plus universelles."),

    ("peur", "fr", 0, "La peur s'empara d'elle quand elle entendit un bruit dans le couloir."),
    ("peur", "fr", 1, "La peur est une réaction naturelle face au danger."),
    ("peur", "fr", 2, "Il ressentait une peur intense à l'idée de parler en public."),

    ("colère", "fr", 0, "Sa colère était difficile à contenir lorsqu'on l'avait trahi."),
    ("colère", "fr", 1, "La colère peut parfois masquer une profonde blessure intérieure."),
    ("colère", "fr", 2, "Il essayait de gérer sa colère avec des techniques de respiration."),

    # ── Spanish controls ──────────────────────────────────────────────────────
    ("pena", "es", 0, "Sentía una gran pena al despedirse de sus amigos de infancia."),
    ("pena", "es", 1, "La pena en su rostro era evidente para todos."),
    ("pena", "es", 2, "La pena de perder a un ser querido nunca desaparece del todo."),

    ("alegría", "es", 0, "La alegría de los niños al ver los regalos era contagiosa."),
    ("alegría", "es", 1, "No podía ocultar su alegría al recibir la noticia."),
    ("alegría", "es", 2, "La alegría es una de las emociones más poderosas del ser humano."),

    ("miedo", "es", 0, "El miedo la paralizó cuando oyó un ruido extraño en la oscuridad."),
    ("miedo", "es", 1, "El miedo es una respuesta natural ante el peligro."),
    ("miedo", "es", 2, "Su miedo a las alturas le impedía disfrutar de los paisajes."),

    ("soledad", "es", 0, "La soledad en la ciudad puede ser más agobiante que en el campo."),
    ("soledad", "es", 1, "Sentía una profunda soledad aunque estaba rodeado de gente."),
    ("soledad", "es", 2, "La soledad es una de las experiencias más universales del ser humano."),

    # ── Dutch controls ────────────────────────────────────────────────────────
    ("vreugde", "nl", 0, "De vreugde van de kinderen bij het zien van de cadeaus was aanstekelijk."),
    ("vreugde", "nl", 1, "Ze kon haar vreugde niet verbergen toen ze het goede nieuws hoorde."),
    ("vreugde", "nl", 2, "Vreugde is een van de meest universele menselijke emoties."),

    ("verdriet", "nl", 0, "Het verdriet na het verlies was moeilijk te dragen."),
    ("verdriet", "nl", 1, "Zijn verdriet was duidelijk zichtbaar op zijn gezicht."),
    ("verdriet", "nl", 2, "Verdriet is een natuurlijke reactie op verlies en teleurstelling."),

    ("angst", "nl", 0, "De angst voor het onbekende hield haar tegen om de stap te zetten."),
    ("angst", "nl", 1, "Zijn angst voor grote menigten werd steeds erger met de tijd."),
    ("angst", "nl", 2, "Angst is een natuurlijke reactie op bedreigende situaties."),

    # ── Norwegian controls ────────────────────────────────────────────────────
    ("glede", "no", 0, "Gleden til barna da de så snøen var smittende for hele familien."),
    ("glede", "no", 1, "Hun kunne ikke skjule gleden sin da hun fikk den gode nyheten."),
    ("glede", "no", 2, "Glede er en av de mest grunnleggende menneskelige følelsene."),

    ("sorg", "no", 0, "Sorgen etter tapet var tung å bære alene."),
    ("sorg", "no", 1, "Hans sorg var tydelig synlig i ansiktet hans."),
    ("sorg", "no", 2, "Sorg er en naturlig reaksjon på tap av noe eller noen kjær."),

    ("frykt", "no", 0, "Frykten for det ukjente hindret henne i å ta sjansen."),
    ("frykt", "no", 1, "Han følte frykt da lyset plutselig sluknet i rommet."),
    ("frykt", "no", 2, "Frykt er en naturlig og nødvendig reaksjon på fare."),

    # ── Italian controls ──────────────────────────────────────────────────────
    ("gioia", "it", 0, "La gioia dei bambini nel vedere i regali era contagiosa."),
    ("gioia", "it", 1, "Non riusciva a nascondere la sua gioia quando ricevette la notizia."),
    ("gioia", "it", 2, "La gioia è una delle emozioni più universali dell'essere umano."),

    ("tristezza", "it", 0, "La tristezza nei suoi occhi era difficile da ignorare."),
    ("tristezza", "it", 1, "Sentiva una profonda tristezza dopo la perdita del suo amico."),
    ("tristezza", "it", 2, "La tristezza può a volte aiutarci a crescere interiormente."),

    ("paura", "it", 0, "La paura la paralizzò quando sentì un rumore strano nel corridoio."),
    ("paura", "it", 1, "La paura è una reazione naturale di fronte al pericolo."),
    ("paura", "it", 2, "La sua paura delle altezze gli impediva di godersi i panorami."),

    # ── Russian controls ──────────────────────────────────────────────────────
    ("радость", "ru", 0, "Радость детей при виде подарков была заразительной для всех вокруг."),
    ("радость", "ru", 1, "Она не могла скрыть свою радость, когда узнала хорошую новость."),
    ("радость", "ru", 2, "Радость — одна из самых глубоких человеческих эмоций."),

    ("грусть", "ru", 0, "Грусть в её глазах была трудно скрыть от окружающих."),
    ("грусть", "ru", 1, "Он ощущал глубокую грусть после потери близкого друга."),
    ("грусть", "ru", 2, "Грусть — естественная реакция на утрату и разочарование."),

    ("страх", "ru", 0, "Страх перед неизвестным удерживал его от принятия решения."),
    ("страх", "ru", 1, "Она почувствовала страх, когда свет внезапно погас в комнате."),
    ("страх", "ru", 2, "Страх — это естественная и необходимая реакция на опасность."),

    # ── Japanese controls ─────────────────────────────────────────────────────
    ("喜び", "ja", 0, "子どもたちのプレゼントを見たときの喜びは周りにも伝わった。"),
    ("喜び", "ja", 1, "彼女は良い知らせを聞いたとき、喜びを隠せなかった。"),
    ("喜び", "ja", 2, "喜びは人間の最も基本的な感情の一つだ。"),

    ("悲しみ", "ja", 0, "彼女の目の悲しみは見ていた全員に伝わった。"),
    ("悲しみ", "ja", 1, "友人を失った後、彼は深い悲しみを感じた。"),
    ("悲しみ", "ja", 2, "悲しみは時として人を成長させることもある。"),

    ("恐怖", "ja", 0, "廊下で物音がしたとき、彼女は恐怖で動けなくなった。"),
    ("恐怖", "ja", 1, "恐怖は危険に対する自然な反応だ。"),
    ("恐怖", "ja", 2, "高所恐怖症のせいで、彼は景色を楽しめなかった。"),

    ("孤独", "ja", 0, "都市の中の孤独は、田舎のそれよりも深く感じられることがある。"),
    ("孤独", "ja", 1, "大勢の人に囲まれていても、彼女は深い孤独を感じていた。"),
    ("孤独", "ja", 2, "孤独は現代社会が抱える最も深刻な問題の一つだ。"),

    # ── Korean controls ───────────────────────────────────────────────────────
    ("기쁨", "ko", 0, "선물을 보는 아이들의 기쁨은 모두에게 전염되었다."),
    ("기쁨", "ko", 1, "그녀는 좋은 소식을 들었을 때 기쁨을 감추지 못했다."),
    ("기쁨", "ko", 2, "기쁨은 인간의 가장 기본적인 감정 중 하나이다."),

    ("슬픔", "ko", 0, "그녀의 눈 속에 담긴 슬픔은 모두가 알아볼 수 있었다."),
    ("슬픔", "ko", 1, "친구를 잃은 후 그는 깊은 슬픔을 느꼈다."),
    ("슬픔", "ko", 2, "슬픔은 상실에 대한 자연스러운 반응이다."),

    ("두려움", "ko", 0, "복도에서 이상한 소리가 들렸을 때 그녀는 두려움으로 얼어붙었다."),
    ("두려움", "ko", 1, "두려움은 위험에 대한 자연스러운 반응이다."),
    ("두려움", "ko", 2, "미지의 것에 대한 두려움이 그를 행동에서 막았다."),

    # ── Turkish controls ──────────────────────────────────────────────────────
    ("sevinç", "tr", 0, "Çocukların hediyeleri görünce duyduğu sevinç çevredekilere de yayıldı."),
    ("sevinç", "tr", 1, "İyi haberi aldığında sevinçten kendini tutamadı."),
    ("sevinç", "tr", 2, "Sevinç, insanın en temel duygularından biridir."),

    ("üzüntü", "tr", 0, "Gözlerindeki üzüntü herkese görünüyordu."),
    ("üzüntü", "tr", 1, "Yakın arkadaşını kaybettikten sonra derin bir üzüntü hissetti."),
    ("üzüntü", "tr", 2, "Üzüntü kayıpların ve hayal kırıklıklarının doğal bir tepkisidir."),

    ("korku", "tr", 0, "Koridorda garip bir ses duyunca korku içinde donup kaldı."),
    ("korku", "tr", 1, "Korku, tehlikeye karşı doğal bir tepkidir."),
    ("korku", "tr", 2, "Bilinmeyenden duyduğu korku onu harekete geçmekten alıkoydu."),

    # ── Cultural nouns ────────────────────────────────────────────────────────
    ("injera", "am", 0, "ኢንጀራ የኢትዮጵያ ዋና ምግብ ነው።"),
    ("injera", "am", 1, "ቤተሰቡ ሁሉም አብሮ ኢንጀራ ይበላሉ።"),
    ("injera", "am", 2, "ኢንጀራ ከጤፍ ዱቄት ተሠርቶ ይጋገራል።"),

    ("brigadeiro", "pt", 0, "A festa de aniversário estava cheia de brigadeiros de chocolate."),
    ("brigadeiro", "pt", 1, "O brigadeiro é o doce mais amado do Brasil, feito de leite condensado e chocolate."),
    ("brigadeiro", "pt", 2, "Ela preparou uma bandeja enorme de brigadeiros para a confraternização."),

    ("stroopwafel", "nl", 0, "Ze legde een stroopwafel op haar koffiekopje om hem warm te laten worden."),
    ("stroopwafel", "nl", 1, "Een stroopwafel is een typisch Nederlands koekje met stroop tussen twee wafels."),
    ("stroopwafel", "nl", 2, "Op kantoor deelde hij stroopwafels uit bij de koffie."),

    ("mole", "es", 0, "El mole negro de Oaxaca se prepara con más de treinta ingredientes distintos."),
    ("mole", "es", 1, "La abuela tardaba todo el día en preparar su receta de mole para las fiestas."),
    ("mole", "es", 2, "El mole es uno de los platos más complejos y representativos de la cocina mexicana."),

    ("lefse", "no", 0, "Bestemor laget alltid lefse til julaften, en tradisjon som hadde vart i generasjoner."),
    ("lefse", "no", 1, "Lefse er et tradisjonelt norsk flatbrød laget av poteter, mel og smør."),
    ("lefse", "no", 2, "De spiste lefse med smør og sukker rundt det store kjøkkenbordet."),

    ("feijoada", "pt", 0, "A feijoada do sábado é uma tradição sagrada nas famílias brasileiras."),
    ("feijoada", "pt", 1, "A feijoada é um ensopado de feijão preto com carnes defumadas, prato nacional do Brasil."),
    ("feijoada", "pt", 2, "Toda semana eles se reuniam para comer feijoada e passar o dia juntos."),

    ("baklava", "tr", 0, "Bayramlarda sofrada mutlaka baklava bulunur."),
    ("baklava", "tr", 1, "Gaziantep baklavası ince yufka ve antep fıstığıyla yapılan bir tatlıdır."),
    ("baklava", "tr", 2, "Komşuya hediye olarak bir tepsi baklava götürdüler."),

    ("kimchi", "ko", 0, "한국의 식탁에서 김치는 빠질 수 없는 반찬이다."),
    ("kimchi", "ko", 1, "김치는 배추를 소금에 절여 고춧가루와 각종 재료를 넣어 발효시킨 음식이다."),
    ("kimchi", "ko", 2, "할머니가 담근 김치는 시중에서 파는 것과 맛이 달랐다."),

    # ── English controls (boundary condition: d_en ≈ 0) ──────────────────────
    ("longing", "en", 0, "She felt a deep longing for her homeland that she could not suppress."),
    ("longing", "en", 1, "His longing for a simpler life grew stronger with every passing year."),
    ("longing", "en", 2, "A profound longing filled her chest as the old melody played."),

    ("sadness", "en", 0, "She felt a deep sadness after the loss that stayed with her for months."),
    ("sadness", "en", 1, "There was a quiet sadness in his eyes that everyone around him noticed."),
    ("sadness", "en", 2, "The sadness of farewell lingered long after the guests had gone."),

    ("joy", "en", 0, "The joy she felt was indescribable when she finally held her child."),
    ("joy", "en", 1, "A sudden burst of joy came over him as the music began to play."),
    ("joy", "en", 2, "Joy is one of the most powerful and universal of human emotions."),

    ("fear", "en", 0, "She felt sudden fear when the lights went out and the room fell silent."),
    ("fear", "en", 1, "The fear of the unknown is one of the most paralyzing human experiences."),
    ("fear", "en", 2, "He tried to hide his fear but his hands gave him away."),

    ("coziness", "en", 0, "The warm fire created a sense of coziness that filled the whole room."),
    ("coziness", "en", 1, "She wrapped herself in a blanket, savoring the coziness of the afternoon."),
    ("coziness", "en", 2, "There is a special coziness to a rainy day spent indoors with good company."),

    ("nostalgia", "en", 0, "A wave of nostalgia washed over her at the sight of the old photograph."),
    ("nostalgia", "en", 1, "He felt nostalgia for the summers of his childhood whenever he smelled pine."),
    ("nostalgia", "en", 2, "Nostalgia is the bittersweet longing for a past that may never have existed."),

    ("melancholy", "en", 0, "A sense of melancholy settled over her in the grey autumn afternoons."),
    ("melancholy", "en", 1, "There was a pleasant melancholy in listening to the rain at night."),
    ("melancholy", "en", 2, "His melancholy was not despair, but a quiet, heavy sadness."),

    ("resilience", "en", 0, "Her resilience helped her through the hardest times in her life."),
    ("resilience", "en", 1, "The resilience of the community after the disaster was inspiring to all."),
    ("resilience", "en", 2, "Resilience is not the absence of pain but the capacity to recover from it."),

    # ── Random baseline (mismatched word → unrelated anchor) ─────────────────
    ("chuva", "pt", 0, "A chuva caiu o dia todo sem parar."),
    ("chuva", "pt", 1, "Ele ficou completamente molhado na chuva forte."),
    ("chuva", "pt", 2, "A chuva estava muito forte esta manhã cedo."),

    ("hund", "da", 0, "Hunden løb glad gennem parken om morgenen."),
    ("hund", "da", 1, "Hun gik tur med sin hund langs åen."),
    ("hund", "da", 2, "Hunden gjøede højt ved synet af den fremmede kat."),

    ("Stuhl", "de", 0, "Er setzte sich auf den Stuhl am Fenster und schaute hinaus."),
    ("Stuhl", "de", 1, "Der Stuhl stand neben dem alten Tisch im Wohnzimmer."),
    ("Stuhl", "de", 2, "Sie kaufte einen neuen Stuhl für das Büro."),

    ("llaw", "cy", 0, "Rhoddodd hi ei llaw allan i'w gyffwrdd yn dyner."),
    ("llaw", "cy", 1, "Mae ei llaw yn oer iawn yn y gaeaf."),
    ("llaw", "cy", 2, "Estynnodd ei llaw i'r plentyn bach oedd yn sefyll wrth ei ymyl."),

    ("kala", "fi", 0, "Hän pyytää kalaa järvessä joka kesä."),
    ("kala", "fi", 1, "Kala oli tuore ja erittäin maukas illalliseksi."),
    ("kala", "fi", 2, "Lapsi näki kalan uivan hitaasti vedessä."),

    ("arbre", "fr", 0, "L'arbre centenaire dominait la place du village depuis toujours."),
    ("arbre", "fr", 1, "Elle s'assit sous l'arbre pour lire son livre au calme."),
    ("arbre", "fr", 2, "Les feuilles de l'arbre tombaient doucement en automne."),

    ("perro", "es", 0, "El perro corrió feliz por el parque durante toda la tarde."),
    ("perro", "es", 1, "Su perro la esperaba cada día a la puerta de casa."),
    ("perro", "es", 2, "El perro ladró fuerte al ver al cartero llegar."),

    ("tafel", "nl", 0, "De tafel in de woonkamer is van oud eikenhout gemaakt."),
    ("tafel", "nl", 1, "Ze dekten de tafel voor tien personen voor het kerstdiner."),
    ("tafel", "nl", 2, "Het kind kleurde een tekening aan de keukentafel."),
]

ANCHOR_SENTENCES = {
    # untranslatable anchors
    "longing":         "She felt a deep longing for her homeland.",
    "improvisation":   "She relied on improvisation to solve the unexpected problem.",
    "coziness":        "The warm fire created a sense of coziness in the room.",
    "egalitarianism":  "Egalitarianism is a core value in many Scandinavian cultures.",
    "acceptance":      "She found peace through acceptance of what she could not change.",
    "gloating":        "He could not hide his gloating at his rival's failure.",
    "yearning":        "She felt a deep yearning for something she could not name.",
    "melancholy":      "A sense of melancholy settled over her in the autumn.",
    "belonging":       "She finally felt a deep sense of belonging in this community.",
    "warmth":          "The room was filled with a gentle warmth that put everyone at ease.",
    "nostalgia":       "A wave of nostalgia washed over her at the old photograph.",
    "enthusiasm":      "She threw herself into the project with great enthusiasm.",
    "comfort":         "She found great comfort in the familiar surroundings.",
    "familiarity":     "There was a deep familiarity in the way he moved through the old house.",
    "resilience":      "Her resilience helped her through the hardest times.",
    "cooperation":     "Their cooperation made the difficult task much easier.",
    "embarrassment":   "He felt deep embarrassment at his public mistake.",
    "solitude":        "She embraced solitude as an opportunity for reflection.",
    "disorientation":  "The disorientation of arriving in a foreign city was overwhelming.",
    "reunion":         "The reunion of old friends filled the room with warmth and laughter.",
    "wonder":          "She looked at the night sky with a sense of childlike wonder.",
    "wandering":       "He spent the afternoon wandering through streets with no destination.",
    "predawn":         "In the predawn hours, the streets were completely empty and still.",
    "inspiration":     "The music filled her with a sudden burst of inspiration.",
    "togetherness":    "The long meal was filled with a deep sense of togetherness.",
    "shame":           "She felt shame on behalf of her friend's embarrassing moment.",
    "conviviality":    "The evening was full of conviviality and shared laughter.",
    "refreshment":     "A walk in the fresh air brought a feeling of refreshment and clarity.",
    "anticipation":    "The anticipation before the journey was almost as exciting as the trip.",
    "wilderness":      "The vast wilderness stretched out before them with no trace of roads.",
    "community":       "The community came together to support those in need.",
    "leisure":         "He spent the warm afternoon in complete leisure without a care.",
    "grace":           "She moved with a natural grace that required no effort.",
    "drowsiness":      "A pleasant drowsiness came over him after the large meal.",
    "promenade":       "The evening promenade brought the whole town out to socialize.",
    "anguish":         "The anguish he felt was deep and difficult to articulate.",
    "spirit":          "Her spirit was indomitable, even in the darkest of times.",
    "vastness":        "The vastness of the ocean filled her with awe and humility.",
    "imperfection":    "She found beauty in imperfection rather than flawlessness.",
    "bittersweetness": "There was a bittersweetness to watching the last leaves fall.",
    "purpose":         "He woke each day with a clear sense of purpose and direction.",
    "dependence":      "The child's dependence on her mother was total and trusting.",
    "grief":           "The grief he carried after the loss was immense and slow to heal.",
    "awareness":       "Her awareness of the emotional atmosphere in the room was remarkable.",
    "attachment":      "A deep attachment formed between them over years of shared life.",
    "destiny":         "She believed their meeting was more than chance — it was destiny.",
    "contentment":     "A quiet contentment settled over him as he sat in the evening light.",
    "tenderness":      "She touched his hand with great tenderness.",
    "satisfaction":    "He felt deep satisfaction after completing the project.",
    # control anchors (exact translations)
    "sadness":         "She felt a deep sadness after the loss.",
    "joy":             "The joy she felt was indescribable.",
    "anger":           "His anger was difficult to hide.",
    "loneliness":      "He felt a deep loneliness despite being surrounded by people.",
    "fear":            "She felt sudden fear when the lights went out.",
    "grief":           "His grief after the loss was overwhelming.",
    "sorrow":          "His sorrow after the loss was visible to everyone around him.",
    "anxiety":         "She felt a growing anxiety as the deadline approached.",
    "love":            "She felt a profound love that she had never known before.",
    # cultural noun anchors
    "bread":           "She bought a fresh loaf of bread from the local bakery.",
    "sweet":           "He gave her a small sweet as a token of affection.",
    "pastry":          "The bakery displayed its finest pastry in the window.",
    "sauce":           "The sauce simmered slowly on the stove for hours.",
    "flatbread":       "They tore the flatbread and shared it around the table.",
    "stew":            "A pot of stew bubbled on the stove filling the house with warmth.",
    "fermented":       "The fermented vegetables had a sharp and complex flavor.",
    # random baseline anchors (unrelated to source words)
    "democracy":       "Democracy requires active participation from its citizens.",
    "mathematics":     "Mathematics is the language of the universe.",
    "geography":       "Geography shapes the culture and economy of a region.",
    "architecture":    "The architecture of the building reflected centuries of history.",
    "electricity":     "Electricity transformed the way people lived and worked.",
    "capitalism":      "Capitalism relies on market competition to allocate resources.",
    "bicycle":         "She rode her bicycle to work every morning.",
    "philosophy":      "Philosophy asks questions that science alone cannot answer.",
}


# ── Write CSVs ────────────────────────────────────────────────────────────────

def main():
    os.makedirs("data", exist_ok=True)

    # words.csv
    with open("data/words.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "lang", "anchor", "category", "mbert_ok"])
        for row in WORDS:
            writer.writerow(row)
    print(f"Wrote {len(WORDS)} words to data/words.csv")

    # sentences.csv
    with open("data/sentences.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "lang", "sent_idx", "sentence"])
        for row in SENTENCES:
            writer.writerow(row)
    print(f"Wrote {len(SENTENCES)} sentences to data/sentences.csv")

    # anchor_sentences.csv
    with open("data/anchor_sentences.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["anchor", "sentence"])
        for anchor, sentence in ANCHOR_SENTENCES.items():
            writer.writerow([anchor, sentence])
    print(f"Wrote {len(ANCHOR_SENTENCES)} anchors to data/anchor_sentences.csv")

    # Summary by category
    from collections import Counter
    cats = Counter(row[3] for row in WORDS)
    langs = Counter(row[1] for row in WORDS)
    print("\nCategory breakdown:")
    for cat, n in sorted(cats.items()):
        print(f"  {cat:<20s} {n:3d}")
    print("\nLanguage breakdown:")
    for lang, n in sorted(langs.items()):
        print(f"  {lang:<6s} {n:3d}")

    # Validate: every word has exactly 3 sentences
    from collections import defaultdict
    sent_counts = defaultdict(int)
    for word, lang, idx, _ in SENTENCES:
        sent_counts[(word, lang)] += 1
    missing = [(w, l) for (w, l), n in sent_counts.items() if n != 3]
    no_sents = [(row[0], row[1]) for row in WORDS if (row[0], row[1]) not in sent_counts]
    if missing:
        print(f"\nWARNING: {len(missing)} words don't have exactly 3 sentences: {missing}")
    if no_sents:
        print(f"\nWARNING: {len(no_sents)} words have NO sentences: {no_sents}")
    # Validate: every anchor has a sentence
    all_anchors = set(row[2] for row in WORDS)
    missing_anchors = all_anchors - set(ANCHOR_SENTENCES.keys())
    if missing_anchors:
        print(f"\nWARNING: anchors missing from ANCHOR_SENTENCES: {missing_anchors}")
    if not missing and not no_sents and not missing_anchors:
        print("\nAll validation checks passed.")


if __name__ == "__main__":
    main()
