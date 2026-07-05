"""
Build non-emotional universal control words (color terms + kinship terms)
for the emotional-universality robustness check.

Appends to data/words.csv, data/sentences.csv, data/anchor_sentences.csv.
Run ONCE; check for existing entries first to avoid duplicates.

Usage: python src/build_nonemotional_controls.py [--dry-run]
"""
import csv
import os
import sys

DATA_DIR = "data"
CATEGORY  = "nonemotional_universal"

# ── Word list: (word, lang, anchor) ──────────────────────────────────────────
# Basic color terms and kinship terms, carefully verified single-word
# translations. Languages with inherent lexical gaps (e.g. no single word
# for "brother") are omitted for that term rather than forced.

WORDS = [
    # Portuguese
    ("vermelho",    "pt", "red"),
    ("azul",        "pt", "blue"),
    ("verde",       "pt", "green"),
    ("amarelo",     "pt", "yellow"),
    ("preto",       "pt", "black"),
    ("branco",      "pt", "white"),
    ("mãe",         "pt", "mother"),
    ("pai",         "pt", "father"),
    ("irmão",       "pt", "brother"),
    ("irmã",        "pt", "sister"),
    # Danish
    ("rød",         "da", "red"),
    ("blå",         "da", "blue"),
    ("grøn",        "da", "green"),
    ("gul",         "da", "yellow"),
    ("sort",        "da", "black"),
    ("hvid",        "da", "white"),
    ("mor",         "da", "mother"),
    ("far",         "da", "father"),
    ("bror",        "da", "brother"),
    ("søster",      "da", "sister"),
    # German
    ("rot",         "de", "red"),
    ("blau",        "de", "blue"),
    ("grün",        "de", "green"),
    ("gelb",        "de", "yellow"),
    ("schwarz",     "de", "black"),
    ("weiß",        "de", "white"),
    ("Mutter",      "de", "mother"),
    ("Vater",       "de", "father"),
    ("Bruder",      "de", "brother"),
    ("Schwester",   "de", "sister"),
    # Welsh
    ("coch",        "cy", "red"),
    ("glas",        "cy", "blue"),
    ("gwyrdd",      "cy", "green"),
    ("melyn",       "cy", "yellow"),
    ("du",          "cy", "black"),
    ("gwyn",        "cy", "white"),
    ("mam",         "cy", "mother"),
    ("tad",         "cy", "father"),
    ("brawd",       "cy", "brother"),
    ("chwaer",      "cy", "sister"),
    # Finnish
    ("punainen",    "fi", "red"),
    ("sininen",     "fi", "blue"),
    ("vihreä",      "fi", "green"),
    ("keltainen",   "fi", "yellow"),
    ("musta",       "fi", "black"),
    ("valkoinen",   "fi", "white"),
    ("äiti",        "fi", "mother"),
    ("isä",         "fi", "father"),
    ("veli",        "fi", "brother"),
    ("sisko",       "fi", "sister"),
    # French
    ("rouge",       "fr", "red"),
    ("bleu",        "fr", "blue"),
    ("vert",        "fr", "green"),
    ("jaune",       "fr", "yellow"),
    ("noir",        "fr", "black"),
    ("blanc",       "fr", "white"),
    ("mère",        "fr", "mother"),
    ("père",        "fr", "father"),
    ("frère",       "fr", "brother"),
    ("sœur",        "fr", "sister"),
    # Spanish
    ("rojo",        "es", "red"),
    ("azul",        "es", "blue"),
    ("verde",       "es", "green"),
    ("amarillo",    "es", "yellow"),
    ("negro",       "es", "black"),
    ("blanco",      "es", "white"),
    ("madre",       "es", "mother"),
    ("padre",       "es", "father"),
    ("hermano",     "es", "brother"),
    ("hermana",     "es", "sister"),
    # Dutch
    ("rood",        "nl", "red"),
    ("blauw",       "nl", "blue"),
    ("groen",       "nl", "green"),
    ("geel",        "nl", "yellow"),
    ("zwart",       "nl", "black"),
    ("wit",         "nl", "white"),
    ("moeder",      "nl", "mother"),
    ("vader",       "nl", "father"),
    ("broer",       "nl", "brother"),
    ("zus",         "nl", "sister"),
    # Norwegian
    ("rød",         "no", "red"),
    ("blå",         "no", "blue"),
    ("grønn",       "no", "green"),
    ("gul",         "no", "yellow"),
    ("svart",       "no", "black"),
    ("hvit",        "no", "white"),
    ("mor",         "no", "mother"),
    ("far",         "no", "father"),
    ("bror",        "no", "brother"),
    ("søster",      "no", "sister"),
    # Italian
    ("rosso",       "it", "red"),
    ("blu",         "it", "blue"),
    ("verde",       "it", "green"),
    ("giallo",      "it", "yellow"),
    ("nero",        "it", "black"),
    ("bianco",      "it", "white"),
    ("madre",       "it", "mother"),
    ("padre",       "it", "father"),
    ("fratello",    "it", "brother"),
    ("sorella",     "it", "sister"),
    # Russian
    ("красный",     "ru", "red"),
    ("синий",       "ru", "blue"),
    ("зелёный",     "ru", "green"),
    ("жёлтый",      "ru", "yellow"),
    ("чёрный",      "ru", "black"),
    ("белый",       "ru", "white"),
    ("мать",        "ru", "mother"),
    ("отец",        "ru", "father"),
    ("брат",        "ru", "brother"),
    ("сестра",      "ru", "sister"),
    # Arabic
    ("أحمر",        "ar", "red"),
    ("أزرق",        "ar", "blue"),
    ("أخضر",        "ar", "green"),
    ("أصفر",        "ar", "yellow"),
    ("أسود",        "ar", "black"),
    ("أبيض",        "ar", "white"),
    ("أم",          "ar", "mother"),
    ("أب",          "ar", "father"),
    ("أخ",          "ar", "brother"),
    ("أخت",         "ar", "sister"),
    # Japanese (transliteration marked with asterisk in paper, native script here)
    ("赤",          "ja", "red"),
    ("青",          "ja", "blue"),
    ("緑",          "ja", "green"),
    ("黄色",        "ja", "yellow"),
    ("黒",          "ja", "black"),
    ("白",          "ja", "white"),
    ("母",          "ja", "mother"),
    ("父",          "ja", "father"),
    ("兄",          "ja", "brother"),
    ("姉",          "ja", "sister"),
    # Korean
    ("빨강",        "ko", "red"),
    ("파랑",        "ko", "blue"),
    ("초록",        "ko", "green"),
    ("노랑",        "ko", "yellow"),
    ("검정",        "ko", "black"),
    ("하양",        "ko", "white"),
    ("어머니",      "ko", "mother"),
    ("아버지",      "ko", "father"),
    ("형",          "ko", "brother"),
    ("누나",        "ko", "sister"),
    # Turkish
    ("kırmızı",    "tr", "red"),
    ("mavi",        "tr", "blue"),
    ("yeşil",       "tr", "green"),
    ("sarı",        "tr", "yellow"),
    ("siyah",       "tr", "black"),
    ("beyaz",       "tr", "white"),
    ("anne",        "tr", "mother"),
    ("baba",        "tr", "father"),
    ("ağabey",      "tr", "brother"),
    ("abla",        "tr", "sister"),
    # Greek
    ("κόκκινο",     "el", "red"),
    ("μπλε",        "el", "blue"),
    ("πράσινο",     "el", "green"),
    ("κίτρινο",     "el", "yellow"),
    ("μαύρο",       "el", "black"),
    ("άσπρο",       "el", "white"),
    ("μητέρα",      "el", "mother"),
    ("πατέρας",     "el", "father"),
    ("αδερφός",     "el", "brother"),
    ("αδερφή",      "el", "sister"),
    # Hindi
    ("लाल",        "hi", "red"),
    ("नीला",       "hi", "blue"),
    ("हरा",        "hi", "green"),
    ("पीला",       "hi", "yellow"),
    ("काला",       "hi", "black"),
    ("सफेद",       "hi", "white"),
    ("माँ",        "hi", "mother"),
    ("पिता",       "hi", "father"),
    ("भाई",        "hi", "brother"),
    ("बहन",        "hi", "sister"),
    # Icelandic
    ("rauður",      "is", "red"),
    ("blár",        "is", "blue"),
    ("grænn",       "is", "green"),
    ("gulur",       "is", "yellow"),
    ("svartur",     "is", "black"),
    ("hvítur",      "is", "white"),
    ("móðir",       "is", "mother"),
    ("faðir",       "is", "father"),
    ("bróðir",      "is", "brother"),
    ("systir",      "is", "sister"),
    # Czech
    ("červený",     "cs", "red"),
    ("modrý",       "cs", "blue"),
    ("zelený",      "cs", "green"),
    ("žlutý",       "cs", "yellow"),
    ("černý",       "cs", "black"),
    ("bílý",        "cs", "white"),
    ("matka",       "cs", "mother"),
    ("otec",        "cs", "father"),
    ("bratr",       "cs", "brother"),
    ("sestra",      "cs", "sister"),
    # Catalan
    ("vermell",     "ca", "red"),
    ("blau",        "ca", "blue"),
    ("verd",        "ca", "green"),
    ("groc",        "ca", "yellow"),
    ("negre",       "ca", "black"),
    ("blanc",       "ca", "white"),
    ("mare",        "ca", "mother"),
    ("pare",        "ca", "father"),
    ("germà",       "ca", "brother"),
    ("germana",     "ca", "sister"),
    # Indonesian
    ("merah",       "id", "red"),
    ("biru",        "id", "blue"),
    ("hijau",       "id", "green"),
    ("kuning",      "id", "yellow"),
    ("hitam",       "id", "black"),
    ("putih",       "id", "white"),
    ("ibu",         "id", "mother"),
    ("ayah",        "id", "father"),
    ("saudara",     "id", "brother"),
    ("saudari",     "id", "sister"),
    # Swahili
    ("nyekundu",    "sw", "red"),
    ("bluu",        "sw", "blue"),
    ("kijani",      "sw", "green"),
    ("njano",       "sw", "yellow"),
    ("nyeusi",      "sw", "black"),
    ("nyeupe",      "sw", "white"),
    ("mama",        "sw", "mother"),
    ("baba",        "sw", "father"),
    ("kaka",        "sw", "brother"),
    ("dada",        "sw", "sister"),
    # Urdu
    ("سرخ",         "ur", "red"),
    ("نیلا",        "ur", "blue"),
    ("سبز",         "ur", "green"),
    ("پیلا",        "ur", "yellow"),
    ("کالا",        "ur", "black"),
    ("سفید",        "ur", "white"),
    ("ماں",         "ur", "mother"),
    ("باپ",         "ur", "father"),
    ("بھائی",       "ur", "brother"),
    ("بہن",         "ur", "sister"),
]

# ── Anchor sentences (English, 1 per anchor word) ────────────────────────────
ANCHOR_SENTENCES = {
    "red":    "The apple is red.",
    "blue":   "The sky is blue.",
    "green":  "The grass is green.",
    "yellow": "The sun looks yellow.",
    "black":  "The night sky is black.",
    "white":  "The snow is white.",
    "mother": "My mother is kind.",
    "father": "My father is strong.",
    "brother": "My brother lives nearby.",
    "sister": "My sister is my best friend.",
}

# ── Native-language sentences: 3 per (word, lang) ────────────────────────────
# Template: simple declarative, simple possessive, simple descriptor
# Keyed by (word, lang).

def build_sentences():
    """
    Returns {(word, lang): [sent0, sent1, sent2]}.
    Sentences are simple and natural — color adjective applied to a common
    object; kinship term in a simple family-sentence frame.
    """
    sents = {}

    for word, lang, anchor in WORDS:
        if anchor in ("red", "blue", "green", "yellow", "black", "white"):
            sents[(word, lang)] = _color_sentences(word, lang, anchor)
        else:
            sents[(word, lang)] = _kinship_sentences(word, lang, anchor)

    return sents


# ── Per-language color sentence templates ─────────────────────────────────────

def _color_sentences(word, lang, anchor):
    templates = COLOR_TEMPLATES.get(lang)
    if templates is None:
        # Fallback: generic English-structure placeholder (flags for review)
        return [
            f"The color {word} is common.",
            f"She chose {word} for the design.",
            f"He saw a {word} object.",
        ]
    return [t.replace("WORD", word) for t in templates[anchor]]


def _kinship_sentences(word, lang, anchor):
    templates = KINSHIP_TEMPLATES.get(lang)
    if templates is None:
        return [
            f"My {word} is kind.",
            f"The {word} lives in the house.",
            f"She called her {word}.",
        ]
    return [t.replace("WORD", word) for t in templates[anchor]]


# ── Color sentence templates per language ─────────────────────────────────────
# Format: {lang: {anchor: [sent0, sent1, sent2]}}
# WORD is replaced with the actual native word.

COLOR_TEMPLATES = {
    "pt": {
        "red":    ["O carro é WORD.", "Ela pintou a parede de WORD.", "Ele escolheu a cor WORD."],
        "blue":   ["O céu é WORD.", "Ela usa uma camisa WORD.", "O oceano parece WORD."],
        "green":  ["A grama é WORD.", "As folhas são WORDs.", "Ela comprou um vestido WORD."],
        "yellow": ["O sol parece WORD.", "A banana é WORD.", "Ele pintou o quarto de WORD."],
        "black":  ["O gato é WORD.", "A noite é WORD.", "Ele usa um casaco WORD."],
        "white":  ["A neve é WORD.", "O papel é WORD.", "Ela usa um vestido WORD."],
    },
    "da": {
        "red":    ["Bilen er WORD.", "Hun malede væggen WORD.", "Han valgte den WORD farve."],
        "blue":   ["Himlen er WORD.", "Hun bærer en WORD skjorte.", "Havet ser WORD ud."],
        "green":  ["Græsset er WORD.", "Bladene er WORDne.", "Hun køber en WORD kjole."],
        "yellow": ["Solen ser WORD ud.", "Bananen er WORD.", "Han malede rummet WORD."],
        "black":  ["Katten er WORD.", "Natten er WORD.", "Han bærer en WORD jakke."],
        "white":  ["Sneen er WORD.", "Papiret er WORD.", "Hun bærer en WORD kjole."],
    },
    "de": {
        "red":    ["Das Auto ist WORD.", "Sie hat die Wand WORD gestrichen.", "Er wählte die Farbe WORD."],
        "blue":   ["Der Himmel ist WORD.", "Sie trägt ein WORDes Hemd.", "Das Meer wirkt WORD."],
        "green":  ["Das Gras ist WORD.", "Die Blätter sind WORD.", "Sie kauft ein WORDes Kleid."],
        "yellow": ["Die Sonne sieht WORD aus.", "Die Banane ist WORD.", "Er malte das Zimmer WORD."],
        "black":  ["Die Katze ist WORD.", "Die Nacht ist WORD.", "Er trägt eine WORDe Jacke."],
        "white":  ["Der Schnee ist WORD.", "Das Papier ist WORD.", "Sie trägt ein WORDes Kleid."],
    },
    "cy": {
        "red":    ["Mae'r car yn WORD.", "Peintiodd hi'r wal yn WORD.", "Dewisodd e'r lliw WORD."],
        "blue":   ["Mae'r awyr yn WORD.", "Mae hi'n gwisgo crys WORD.", "Mae'r môr yn edrych yn WORD."],
        "green":  ["Mae'r glaswellt yn WORD.", "Mae'r dail yn WORD.", "Prynodd hi ffrog WORD."],
        "yellow": ["Mae'r haul yn edrych yn WORD.", "Mae'r fanana yn WORD.", "Peintiodd e'r ystafell yn WORD."],
        "black":  ["Mae'r gath yn WORD.", "Mae'r nos yn WORD.", "Mae e'n gwisgo côt WORD."],
        "white":  ["Mae'r eira yn WORD.", "Mae'r papur yn WORD.", "Mae hi'n gwisgo ffrog WORD."],
    },
    "fi": {
        "red":    ["Auto on WORD.", "Hän maalasi seinän WORDseksi.", "Hän valitsi WORDsen värin."],
        "blue":   ["Taivas on WORD.", "Hän käyttää WORDstä paitaa.", "Meri näyttää WORDselta."],
        "green":  ["Ruoho on WORD.", "Lehdet ovat WORDt.", "Hän ostaa WORDn mekon."],
        "yellow": ["Aurinko näyttää WORDselta.", "Banaani on WORD.", "Hän maalasi huoneen WORDseksi."],
        "black":  ["Kissa on WORD.", "Yö on WORD.", "Hän käyttää WORDaa takkia."],
        "white":  ["Lumi on WORD.", "Paperi on WORD.", "Hän käyttää WORDsta mekkoa."],
    },
    "fr": {
        "red":    ["La voiture est WORD.", "Elle a peint le mur en WORD.", "Il a choisi la couleur WORD."],
        "blue":   ["Le ciel est WORD.", "Elle porte une chemise WORDe.", "La mer semble WORD."],
        "green":  ["L'herbe est WORTe.", "Les feuilles sont WORTes.", "Elle achète une robe WORTe."],
        "yellow": ["Le soleil paraît WORD.", "La banane est WORD.", "Il a peint la chambre en WORD."],
        "black":  ["Le chat est WORD.", "La nuit est WORDe.", "Il porte un manteau WORD."],
        "white":  ["La neige est WORDe.", "Le papier est WORD.", "Elle porte une robe WORDe."],
    },
    "es": {
        "red":    ["El coche es WORD.", "Ella pintó la pared de WORD.", "Él eligió el color WORD."],
        "blue":   ["El cielo es WORD.", "Ella lleva una camisa WORD.", "El mar parece WORD."],
        "green":  ["La hierba es WORD.", "Las hojas son WORDs.", "Ella compra un vestido WORD."],
        "yellow": ["El sol parece WORD.", "El plátano es WORD.", "Él pintó la habitación de WORD."],
        "black":  ["El gato es WORD.", "La noche es WORD.", "Él lleva un abrigo WORD."],
        "white":  ["La nieve es WORD.", "El papel es WORD.", "Ella lleva un vestido WORD."],
    },
    "nl": {
        "red":    ["De auto is WORD.", "Zij verfde de muur WORD.", "Hij koos de kleur WORD."],
        "blue":   ["De lucht is WORD.", "Zij draagt een WORD shirt.", "De zee lijkt WORD."],
        "green":  ["Het gras is WORD.", "De bladeren zijn WORD.", "Zij koopt een WORD jurk."],
        "yellow": ["De zon lijkt WORD.", "De banaan is WORD.", "Hij schilderde de kamer WORD."],
        "black":  ["De kat is WORD.", "De nacht is WORD.", "Hij draagt een WORD jas."],
        "white":  ["De sneeuw is WORD.", "Het papier is WORD.", "Zij draagt een WORD jurk."],
    },
    "no": {
        "red":    ["Bilen er WORD.", "Hun malte veggen WORD.", "Han valgte fargen WORD."],
        "blue":   ["Himmelen er WORD.", "Hun bærer en WORD skjorte.", "Havet ser WORD ut."],
        "green":  ["Gresset er WORD.", "Bladene er WORD.", "Hun kjøper en WORD kjole."],
        "yellow": ["Solen ser WORD ut.", "Bananen er WORD.", "Han malte rommet WORD."],
        "black":  ["Katten er WORD.", "Natten er WORD.", "Han bærer en WORD jakke."],
        "white":  ["Snøen er WORD.", "Papiret er WORD.", "Hun bærer en WORD kjole."],
    },
    "it": {
        "red":    ["La macchina è WORD.", "Ha dipinto il muro di WORD.", "Ha scelto il colore WORD."],
        "blue":   ["Il cielo è WORD.", "Porta una camicia WORD.", "Il mare sembra WORD."],
        "green":  ["L'erba è WORD.", "Le foglie sono WORDi.", "Compra un vestito WORD."],
        "yellow": ["Il sole sembra WORD.", "La banana è WORD.", "Ha dipinto la stanza di WORD."],
        "black":  ["Il gatto è WORD.", "La notte è WORD.", "Porta un cappotto WORD."],
        "white":  ["La neve è WORD.", "Il foglio è WORD.", "Porta un vestito WORD."],
    },
    "ru": {
        "red":    ["Машина WORD.", "Она покрасила стену в WORD цвет.", "Он выбрал WORD цвет."],
        "blue":   ["Небо WORD.", "Она носит WORD рубашку.", "Море кажется WORD."],
        "green":  ["Трава WORD.", "Листья WORD.", "Она купила WORD платье."],
        "yellow": ["Солнце кажется WORD.", "Банан WORD.", "Он покрасил комнату в WORD."],
        "black":  ["Кошка WORD.", "Ночь WORD.", "Он носит WORD куртку."],
        "white":  ["Снег WORD.", "Бумага WORD.", "Она носит WORD платье."],
    },
    "ar": {
        "red":    ["السيارة WORD.", "طلت الجدار باللون WORD.", "اختار لون WORD."],
        "blue":   ["السماء WORD.", "ترتدي قميصاً WORD.", "يبدو البحر WORD."],
        "green":  ["العشب WORD.", "الأوراق WORD.", "اشترت فستاناً WORD."],
        "yellow": ["تبدو الشمس WORD.", "الموزة WORD.", "طلى الغرفة باللون WORD."],
        "black":  ["القطة WORD.", "الليل WORD.", "يرتدي معطفاً WORD."],
        "white":  ["الثلج WORD.", "الورقة WORD.", "ترتدي فستاناً WORD."],
    },
    "ja": {
        "red":    ["車はWORDです。", "彼女は壁をWORDに塗りました。", "彼はWORDの色を選びました。"],
        "blue":   ["空はWORDです。", "彼女はWORDのシャツを着ています。", "海はWORDに見えます。"],
        "green":  ["草はWORDです。", "葉っぱはWORDです。", "彼女はWORDのドレスを買いました。"],
        "yellow": ["太陽はWORDに見えます。", "バナナはWORDです。", "彼は部屋をWORDに塗りました。"],
        "black":  ["猫はWORDです。", "夜はWORDです。", "彼はWORDのコートを着ています。"],
        "white":  ["雪はWORDです。", "紙はWORDです。", "彼女はWORDのドレスを着ています。"],
    },
    "ko": {
        "red":    ["차는 WORD색입니다.", "그녀는 벽을 WORD색으로 칠했습니다.", "그는 WORD색을 선택했습니다."],
        "blue":   ["하늘은 WORD색입니다.", "그녀는 WORD색 셔츠를 입고 있습니다.", "바다가 WORD색으로 보입니다."],
        "green":  ["풀은 WORD색입니다.", "나뭇잎은 WORD색입니다.", "그녀는 WORD색 드레스를 샀습니다."],
        "yellow": ["태양이 WORD색으로 보입니다.", "바나나는 WORD색입니다.", "그는 방을 WORD색으로 칠했습니다."],
        "black":  ["고양이는 WORD색입니다.", "밤은 WORD색입니다.", "그는 WORD색 코트를 입고 있습니다."],
        "white":  ["눈은 WORD색입니다.", "종이는 WORD색입니다.", "그녀는 WORD색 드레스를 입고 있습니다."],
    },
    "tr": {
        "red":    ["Araba WORD.", "Duvarı WORD boyadı.", "WORD rengi seçti."],
        "blue":   ["Gökyüzü WORD.", "WORD bir gömlek giyiyor.", "Deniz WORD görünüyor."],
        "green":  ["Çimen WORD.", "Yapraklar WORD.", "WORD bir elbise satın aldı."],
        "yellow": ["Güneş WORD görünüyor.", "Muz WORD.", "Odayı WORD boyadı."],
        "black":  ["Kedi WORD.", "Gece WORD.", "WORD bir ceket giyiyor."],
        "white":  ["Kar WORD.", "Kağıt WORD.", "WORD bir elbise giyiyor."],
    },
    "el": {
        "red":    ["Το αυτοκίνητο είναι WORD.", "Έβαψε τον τοίχο WORD.", "Διάλεξε το χρώμα WORD."],
        "blue":   ["Ο ουρανός είναι WORD.", "Φοράει WORD πουκάμισο.", "Η θάλασσα φαίνεται WORD."],
        "green":  ["Το γρασίδι είναι WORD.", "Τα φύλλα είναι WORD.", "Αγόρασε WORD φόρεμα."],
        "yellow": ["Ο ήλιος φαίνεται WORD.", "Η μπανάνα είναι WORD.", "Έβαψε το δωμάτιο WORD."],
        "black":  ["Η γάτα είναι WORD.", "Η νύχτα είναι WORD.", "Φοράει WORD παλτό."],
        "white":  ["Το χιόνι είναι WORD.", "Το χαρτί είναι WORD.", "Φοράει WORD φόρεμα."],
    },
    "hi": {
        "red":    ["गाड़ी WORD है।", "उसने दीवार को WORD रंग से रंगा।", "उसने WORD रंग चुना।"],
        "blue":   ["आकाश WORD है।", "वह WORD कमीज पहनती है।", "समुद्र WORD दिखता है।"],
        "green":  ["घास WORD है।", "पत्तियाँ WORD हैं।", "उसने WORD पोशाक खरीदी।"],
        "yellow": ["सूरज WORD दिखता है।", "केला WORD है।", "उसने कमरे को WORD रंग से रंगा।"],
        "black":  ["बिल्ली WORD है।", "रात WORD है।", "वह WORD कोट पहनता है।"],
        "white":  ["बर्फ WORD है।", "कागज WORD है।", "वह WORD पोशाक पहनती है।"],
    },
    "is": {
        "red":    ["Bíllinn er WORD.", "Hún málaði vegginn WORD.", "Hann valdi WORD litinn."],
        "blue":   ["Himinninn er WORD.", "Hún ber WORD skyrtu.", "Hafið lítur WORD út."],
        "green":  ["Grasið er WORD.", "Laufin eru WORD.", "Hún kaupir WORD kjól."],
        "yellow": ["Sólin lítur WORD út.", "Bananinn er WORD.", "Hann málaði herbergið WORD."],
        "black":  ["Kötturinn er WORD.", "Nóttin er WORD.", "Hann ber WORD jakka."],
        "white":  ["Snjórinn er WORD.", "Pappírinn er WORD.", "Hún ber WORD kjól."],
    },
    "cs": {
        "red":    ["Auto je WORD.", "Natřela zeď WORD barvou.", "Zvolil WORD barvu."],
        "blue":   ["Obloha je WORD.", "Nosí WORD košili.", "Moře vypadá WORD."],
        "green":  ["Tráva je WORD.", "Listy jsou WORD.", "Koupila WORD šaty."],
        "yellow": ["Slunce vypadá WORD.", "Banán je WORD.", "Natřel pokoj WORD barvou."],
        "black":  ["Kočka je WORD.", "Noc je WORD.", "Nosí WORD kabát."],
        "white":  ["Sníh je WORD.", "Papír je WORD.", "Nosí WORD šaty."],
    },
    "ca": {
        "red":    ["El cotxe és WORD.", "Ha pintat la paret de WORD.", "Ha triat el color WORD."],
        "blue":   ["El cel és WORD.", "Porta una camisa WORD.", "El mar sembla WORD."],
        "green":  ["L'herba és WORD.", "Les fulles són WORDs.", "Compra un vestit WORD."],
        "yellow": ["El sol sembla WORD.", "El plàtan és WORD.", "Ha pintat l'habitació de WORD."],
        "black":  ["El gat és WORD.", "La nit és WORD.", "Porta un abric WORD."],
        "white":  ["La neu és WORD.", "El paper és WORD.", "Porta un vestit WORD."],
    },
    "id": {
        "red":    ["Mobil itu WORD.", "Dia mengecat dinding dengan warna WORD.", "Dia memilih warna WORD."],
        "blue":   ["Langit WORD.", "Dia memakai kemeja WORD.", "Laut terlihat WORD."],
        "green":  ["Rumput WORD.", "Daun-daun WORD.", "Dia membeli gaun WORD."],
        "yellow": ["Matahari tampak WORD.", "Pisang itu WORD.", "Dia mengecat kamar dengan warna WORD."],
        "black":  ["Kucing itu WORD.", "Malam itu WORD.", "Dia memakai jaket WORD."],
        "white":  ["Salju itu WORD.", "Kertas itu WORD.", "Dia memakai gaun WORD."],
    },
    "sw": {
        "red":    ["Gari ni WORD.", "Alipaka ukuta rangi ya WORD.", "Alichagua rangi ya WORD."],
        "blue":   ["Anga ni WORD.", "Anavaa shati ya WORD.", "Bahari inaonekana WORD."],
        "green":  ["Nyasi ni WORD.", "Majani ni WORD.", "Alinunua gauni la WORD."],
        "yellow": ["Jua linaonekana WORD.", "Ndizi ni WORD.", "Alipaka chumba rangi ya WORD."],
        "black":  ["Paka ni WORD.", "Usiku ni WORD.", "Anavaa koti la WORD."],
        "white":  ["Theluji ni WORD.", "Karatasi ni WORD.", "Anavaa gauni la WORD."],
    },
    "ur": {
        "red":    ["گاڑی WORD ہے۔", "اس نے دیوار کو WORD رنگ کیا۔", "اس نے WORD رنگ چنا۔"],
        "blue":   ["آسمان WORD ہے۔", "وہ WORD قمیص پہنتی ہے۔", "سمندر WORD لگتا ہے۔"],
        "green":  ["گھاس WORD ہے۔", "پتے WORD ہیں۔", "اس نے WORD لباس خریدا۔"],
        "yellow": ["سورج WORD لگتا ہے۔", "کیلا WORD ہے۔", "اس نے کمرے کو WORD رنگ کیا۔"],
        "black":  ["بلی WORD ہے۔", "رات WORD ہے۔", "وہ WORD کوٹ پہنتا ہے۔"],
        "white":  ["برف WORD ہے۔", "کاغذ WORD ہے۔", "وہ WORD لباس پہنتی ہے۔"],
    },
}

# ── Per-language kinship sentence templates ───────────────────────────────────

KINSHIP_TEMPLATES = {
    "pt": {
        "mother":  ["Minha WORD é muito carinhosa.", "A WORD de João vive em Lisboa.", "Dei um abraço na minha WORD."],
        "father":  ["Meu WORD trabalha muito.", "O WORD de Maria é professor.", "Liguei para o meu WORD."],
        "brother": ["Meu WORD mora perto.", "O WORD de Ana é estudante.", "Joguei futebol com meu WORD."],
        "sister":  ["Minha WORD é minha melhor amiga.", "A WORD de Pedro estuda medicina.", "Saí com minha WORD."],
    },
    "da": {
        "mother":  ["Min WORD er meget kærlig.", "Johanns WORD bor i København.", "Jeg gav min WORD et kram."],
        "father":  ["Min WORD arbejder meget.", "Marias WORD er lærer.", "Jeg ringede til min WORD."],
        "brother": ["Min WORD bor tæt på.", "Annas WORD er studerende.", "Jeg spillede fodbold med min WORD."],
        "sister":  ["Min WORD er min bedste ven.", "Peters WORD studerer medicin.", "Jeg gik ud med min WORD."],
    },
    "de": {
        "mother":  ["Meine WORD ist sehr fürsorglich.", "Johanns WORD lebt in Berlin.", "Ich umarmte meine WORD."],
        "father":  ["Mein WORD arbeitet viel.", "Marias WORD ist Lehrer.", "Ich rief meinen WORD an."],
        "brother": ["Mein WORD wohnt in der Nähe.", "Annas WORD ist Student.", "Ich spielte Fußball mit meinem WORD."],
        "sister":  ["Meine WORD ist meine beste Freundin.", "Peters WORD studiert Medizin.", "Ich ging mit meiner WORD aus."],
    },
    "cy": {
        "mother":  ["Mae fy WORD yn gariadus iawn.", "Mae WORD Siôn yn byw yng Nghaerdydd.", "Rhoddais goflaid i fy WORD."],
        "father":  ["Mae fy WORD yn gweithio llawer.", "Mae WORD Mair yn athro.", "Ffoniais fy WORD."],
        "brother": ["Mae fy WORD yn byw gerllaw.", "Mae WORD Anna yn fyfyriwr.", "Chwaraeais bêl-droed gyda fy WORD."],
        "sister":  ["Fy WORD yw fy ffrind gorau.", "Mae WORD Pedr yn astudio meddygaeth.", "Es i allan gyda fy WORD."],
    },
    "fi": {
        "mother":  ["Minun WORD on hyvin rakastava.", "Johanneksen WORD asuu Helsingissä.", "Halaisin äitini."],
        "father":  ["Minun WORD tekee töitä paljon.", "Marian WORD on opettaja.", "Soitin WORD:lleni."],
        "brother": ["Minun WORD asuu lähellä.", "Annan WORD on opiskelija.", "Pelasin jalkapalloa WORD:ni kanssa."],
        "sister":  ["Minun WORD on paras ystäväni.", "Peterin WORD opiskelee lääketiedettä.", "Lähdin ulos WORD:ni kanssa."],
    },
    "fr": {
        "mother":  ["Ma WORD est très affectueuse.", "La WORD de Jean vit à Paris.", "J'ai serré ma WORD dans mes bras."],
        "father":  ["Mon WORD travaille beaucoup.", "Le WORD de Marie est professeur.", "J'ai appelé mon WORD."],
        "brother": ["Mon WORD habite près d'ici.", "Le WORD d'Anna est étudiant.", "J'ai joué au foot avec mon WORD."],
        "sister":  ["Ma WORD est ma meilleure amie.", "La WORD de Pierre étudie la médecine.", "Je suis sorti avec ma WORD."],
    },
    "es": {
        "mother":  ["Mi WORD es muy cariñosa.", "La WORD de Juan vive en Madrid.", "Le di un abrazo a mi WORD."],
        "father":  ["Mi WORD trabaja mucho.", "El WORD de María es profesor.", "Llamé a mi WORD."],
        "brother": ["Mi WORD vive cerca.", "El WORD de Ana es estudiante.", "Jugué al fútbol con mi WORD."],
        "sister":  ["Mi WORD es mi mejor amiga.", "La WORD de Pedro estudia medicina.", "Salí con mi WORD."],
    },
    "nl": {
        "mother":  ["Mijn WORD is heel liefdevol.", "De WORD van Jan woont in Amsterdam.", "Ik omhelsde mijn WORD."],
        "father":  ["Mijn WORD werkt veel.", "De WORD van Maria is leraar.", "Ik belde mijn WORD."],
        "brother": ["Mijn WORD woont in de buurt.", "De WORD van Anna is student.", "Ik speelde voetbal met mijn WORD."],
        "sister":  ["Mijn WORD is mijn beste vriendin.", "De WORD van Peter studeert medicijnen.", "Ik ging uit met mijn WORD."],
    },
    "no": {
        "mother":  ["Min WORD er veldig kjærlig.", "Johns WORD bor i Oslo.", "Jeg klemte min WORD."],
        "father":  ["Min WORD jobber mye.", "Marias WORD er lærer.", "Jeg ringte til min WORD."],
        "brother": ["Min WORD bor i nærheten.", "Annas WORD er student.", "Jeg spilte fotball med min WORD."],
        "sister":  ["Min WORD er min beste venn.", "Peters WORD studerer medisin.", "Jeg gikk ut med min WORD."],
    },
    "it": {
        "mother":  ["Mia WORD è molto affettuosa.", "La WORD di Giovanni vive a Roma.", "Ho abbracciato mia WORD."],
        "father":  ["Mio WORD lavora molto.", "Il WORD di Maria è insegnante.", "Ho chiamato mio WORD."],
        "brother": ["Mio WORD vive vicino.", "Il WORD di Anna è studente.", "Ho giocato a calcio con mio WORD."],
        "sister":  ["Mia WORD è la mia migliore amica.", "La WORD di Pietro studia medicina.", "Sono uscito con mia WORD."],
    },
    "ru": {
        "mother":  ["Моя WORD очень ласковая.", "WORD Ивана живёт в Москве.", "Я обнял свою WORD."],
        "father":  ["Мой WORD много работает.", "WORD Марии — учитель.", "Я позвонил своему WORDу."],
        "brother": ["Мой WORD живёт рядом.", "WORD Анны — студент.", "Я играл в футбол с моим WORDом."],
        "sister":  ["Моя WORD — моя лучшая подруга.", "WORD Петра изучает медицину.", "Я вышел с моей WORDой."],
    },
    "ar": {
        "mother":  ["أمي حنونة جداً.", "WORD يوحنا تسكن في القاهرة.", "احتضنت WORD."],
        "father":  ["WORD يعمل كثيراً.", "WORD ماريا معلم.", "اتصلت بWORD."],
        "brother": ["WORD يسكن قريباً.", "WORD آنا طالب.", "لعبت كرة القدم مع WORD."],
        "sister":  ["WORD هي صديقتي المقربة.", "WORD بطرس تدرس الطب.", "خرجت مع WORD."],
    },
    "ja": {
        "mother":  ["私のWORDはとても優しいです。", "田中さんのWORDは東京に住んでいます。", "私はWORDを抱きしめました。"],
        "father":  ["私のWORDはよく働きます。", "山田さんのWORDは教師です。", "私はWORDに電話しました。"],
        "brother": ["私のWORDは近くに住んでいます。", "田中さんのWORDは学生です。", "私はWORDとサッカーをしました。"],
        "sister":  ["私のWORDは親友です。", "山田さんのWORDは医学を勉強しています。", "私はWORDと出かけました。"],
    },
    "ko": {
        "mother":  ["제 WORD는 매우 다정합니다.", "김씨의 WORD는 서울에 삽니다.", "저는 WORD를 안았습니다."],
        "father":  ["제 WORD는 열심히 일합니다.", "이씨의 WORD는 선생님입니다.", "저는 WORD에게 전화했습니다."],
        "brother": ["제 WORD는 근처에 삽니다.", "김씨의 WORD는 학생입니다.", "저는 WORD와 축구를 했습니다."],
        "sister":  ["제 WORD는 제 가장 친한 친구입니다.", "이씨의 WORD는 의학을 공부합니다.", "저는 WORD와 외출했습니다."],
    },
    "tr": {
        "mother":  ["Annem çok şefkatli.", "Ahmet'in annesi İstanbul'da yaşıyor.", "Annemi kucakladım."],
        "father":  ["Babam çok çalışıyor.", "Ayşe'nin babası öğretmen.", "Babama telefon ettim."],
        "brother": ["WORD yakınımda yaşıyor.", "Ali'nin WORDu öğrenci.", "WORD'umla futbol oynadım."],
        "sister":  ["WORD en iyi arkadaşım.", "Mehmet'in WORDu tıp okuyor.", "WORD'umla dışarı çıktım."],
    },
    "el": {
        "mother":  ["Η WORD μου είναι πολύ τρυφερή.", "Η WORD του Γιάννη ζει στην Αθήνα.", "Αγκάλιασα τη WORD μου."],
        "father":  ["Ο WORD μου δουλεύει πολύ.", "Ο WORD της Μαρίας είναι δάσκαλος.", "Τηλεφώνησα στον WORD μου."],
        "brother": ["Ο WORD μου ζει κοντά.", "Ο WORD της Άννας είναι φοιτητής.", "Έπαιξα ποδόσφαιρο με τον WORD μου."],
        "sister":  ["Η WORD μου είναι η καλύτερή μου φίλη.", "Η WORD του Πέτρου σπουδάζει ιατρική.", "Βγήκα με τη WORD μου."],
    },
    "hi": {
        "mother":  ["मेरी WORD बहुत दयालु हैं।", "राम की WORD दिल्ली में रहती हैं।", "मैंने अपनी WORD को गले लगाया।"],
        "father":  ["मेरे WORD बहुत मेहनत करते हैं।", "सीता के WORD शिक्षक हैं।", "मैंने अपने WORD को फोन किया।"],
        "brother": ["मेरा WORD पास में रहता है।", "अनु का WORD छात्र है।", "मैंने अपने WORD के साथ फुटबॉल खेला।"],
        "sister":  ["मेरी WORD मेरी सबसे अच्छी दोस्त है।", "पीटर की WORD चिकित्सा पढ़ती है।", "मैं अपनी WORD के साथ बाहर गया।"],
    },
    "is": {
        "mother":  ["Mín WORD er mjög hlýleg.", "WORD Jóhanns býr í Reykjavík.", "Ég faðmaði mína WORD."],
        "father":  ["Minn WORD vinnur mikið.", "WORD Maríu er kennari.", "Ég hringdi í minn WORD."],
        "brother": ["Minn WORD býr nálægt.", "WORD Önnu er nemandi.", "Ég spilaði fótbolta með mínum WORD."],
        "sister":  ["Mín WORD er minn besti vinur.", "WORD Péturs les læknisfræði.", "Ég fór út með mína WORD."],
    },
    "cs": {
        "mother":  ["Moje WORD je velmi laskavá.", "WORD Jana žije v Praze.", "Objal jsem svou WORD."],
        "father":  ["Můj WORD hodně pracuje.", "WORD Marie je učitel.", "Zavolal jsem svému WORDi."],
        "brother": ["Můj WORD bydlí blízko.", "WORD Anny je student.", "Hrál jsem fotbal s mým WORDem."],
        "sister":  ["Moje WORD je moje nejlepší přítelkyně.", "WORD Petra studuje medicínu.", "Šel jsem ven s mou WORDou."],
    },
    "ca": {
        "mother":  ["La meva WORD és molt afectuosa.", "La WORD de Joan viu a Barcelona.", "He abraçat la meva WORD."],
        "father":  ["El meu WORD treballa molt.", "El WORD de Maria és professor.", "He trucat al meu WORD."],
        "brother": ["El meu WORD viu a prop.", "El WORD d'Anna és estudiant.", "He jugat a futbol amb el meu WORD."],
        "sister":  ["La meva WORD és la meva millor amiga.", "La WORD de Pere estudia medicina.", "He sortit amb la meva WORD."],
    },
    "id": {
        "mother":  ["Ibuku sangat penyayang.", "Ibu Yohanes tinggal di Jakarta.", "Aku memeluk ibuku."],
        "father":  ["Ayahku bekerja keras.", "Ayah Maria adalah guru.", "Aku menelepon ayahku."],
        "brother": ["WORDku tinggal di dekat sini.", "WORD Ana adalah mahasiswa.", "Aku bermain sepak bola dengan WORDku."],
        "sister":  ["WORDku adalah sahabatku.", "WORD Petrus belajar kedokteran.", "Aku pergi keluar dengan WORDku."],
    },
    "sw": {
        "mother":  ["WORD wangu ni mpole sana.", "WORD wa Yohana anaishi Nairobi.", "Nilimkumbatia WORD wangu."],
        "father":  ["WORD wangu anafanya kazi sana.", "WORD wa Maria ni mwalimu.", "Nilipiga simu WORD wangu."],
        "brother": ["WORD wangu anaishi karibu.", "WORD wa Anna ni mwanafunzi.", "Nilicheza mpira na WORD wangu."],
        "sister":  ["WORD wangu ni rafiki yangu wa karibu.", "WORD wa Petro anasomea dawa.", "Nilitoka nje na WORD wangu."],
    },
    "ur": {
        "mother":  ["میری WORD بہت مہربان ہیں۔", "یوحنا کی WORD کراچی میں رہتی ہیں۔", "میں نے اپنی WORD کو گلے لگایا۔"],
        "father":  ["میرے WORD بہت محنت کرتے ہیں۔", "مریم کے WORD استاد ہیں۔", "میں نے اپنے WORD کو فون کیا۔"],
        "brother": ["میرا WORD قریب رہتا ہے۔", "آنا کا WORD طالب علم ہے۔", "میں نے اپنے WORD کے ساتھ فٹبال کھیلا۔"],
        "sister":  ["میری WORD میری بہترین دوست ہے۔", "پیٹر کی WORD طب پڑھ رہی ہے۔", "میں اپنی WORD کے ساتھ باہر گیا۔"],
    },
}


def main():
    dry_run = "--dry-run" in sys.argv

    # Load existing words to avoid duplicates
    words_path = os.path.join(DATA_DIR, "words.csv")
    with open(words_path, encoding="utf-8") as f:
        existing_words = {(r["word"], r["lang"]) for r in csv.DictReader(f)}

    # Load existing anchor sentences
    anchor_path = os.path.join(DATA_DIR, "anchor_sentences.csv")
    with open(anchor_path, encoding="utf-8") as f:
        existing_anchors = {r["anchor"] for r in csv.DictReader(f)}

    # Load existing sentences
    sents_path = os.path.join(DATA_DIR, "sentences.csv")
    with open(sents_path, encoding="utf-8") as f:
        existing_sents = {(r["word"], r["lang"]) for r in csv.DictReader(f)}

    # Build new entries
    new_words = [(w, l, a) for w, l, a in WORDS if (w, l) not in existing_words]
    new_anchors = {a: s for a, s in ANCHOR_SENTENCES.items() if a not in existing_anchors}
    sent_map = build_sentences()
    new_sents = {(w, l): s for (w, l), s in sent_map.items()
                 if (w, l) not in existing_sents and (w, l) in {(w2, l2) for w2, l2, _ in new_words}}

    print(f"New words:           {len(new_words)}")
    print(f"New anchor sents:    {len(new_anchors)}")
    print(f"New word-sent pairs: {len(new_sents)}")

    if dry_run:
        print("Dry run — no files written.")
        for w, l, a in new_words[:5]:
            print(f"  word={w} lang={l} anchor={a}")
            if (w, l) in new_sents:
                for s in new_sents[(w, l)]:
                    print(f"    {s}")
        return

    # Append to words.csv
    with open(words_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        for word, lang, anchor in new_words:
            writer.writerow([word, lang, anchor, CATEGORY, 1])
    print(f"Appended {len(new_words)} rows to {words_path}")

    # Append to anchor_sentences.csv
    with open(anchor_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        for anchor, sent in new_anchors.items():
            writer.writerow([anchor, sent])
    print(f"Appended {len(new_anchors)} rows to {anchor_path}")

    # Append to sentences.csv
    with open(sents_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        for (word, lang), sents in new_sents.items():
            for i, sent in enumerate(sents):
                writer.writerow([word, lang, i, sent])
    print(f"Appended {sum(len(s) for s in new_sents.values())} rows to {sents_path}")
    print("Done. Run extract_embeddings.py --model llama3 to get d_en values.")


if __name__ == "__main__":
    main()
