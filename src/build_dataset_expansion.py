"""
Dataset expansion: grow the word list from 50 to 101 untranslatables.

Adds 51 new untranslatable words across 13 new and existing languages,
with matched same-language controls and English anchor sentences.

New languages added: ar, hi, el, sw, th, is, cs, tl, ur, id, ca, iu
Expanded languages: ja (+4), ko (+2), de (+4), pt (+2), fi (+2), no (+2),
                    it (+2), es (+2), nl (+1), cy (+1), ru (+2), tr (+2)

Typological coverage gains:
  - Semitic: Arabic, Urdu
  - Indo-Iranian: Hindi
  - Hellenic: Greek
  - Bantu: Swahili
  - Kra-Dai: Thai
  - North Germanic isolate: Icelandic
  - West Slavic: Czech
  - Austronesian: Tagalog, Indonesian
  - Romance (Iberian): Catalan
  - Eskimo-Aleut: Inuktitut

Usage:
    cd /home/it238/projects/lost-in-the-model
    python src/build_dataset_expansion.py [--dry-run]
    # Appends new rows to data/words.csv, data/sentences.csv,
    # data/anchor_sentences.csv.
    # Safe to re-run: skips entries already present.
"""

import argparse
import csv
import os

DATA_DIR = "data"

# ── New untranslatable words ──────────────────────────────────────────────────
# (word, lang, anchor, mbert_ok)
NEW_UNTRANSLATABLES = [
    # Arabic
    ("tarab",         "ar", "ecstasy",       0),
    ("ghurba",        "ar", "estrangement",  0),
    ("sumud",         "ar", "steadfastness", 0),
    # Hindi
    ("jugaad",        "hi", "ingenuity",     0),
    ("maya",          "hi", "illusion",      0),
    ("lagan",         "hi", "devotion",      0),
    # Greek
    ("filotimo",      "el", "honor",         1),
    ("meraki",        "el", "passion",       1),
    ("kefi",          "el", "festivity",     1),
    # Swahili
    ("ubuntu",        "sw", "solidarity",    1),
    ("pole",          "sw", "sympathy",      1),
    # Thai
    ("kreng-jai",     "th", "deference",     0),
    ("sanuk",         "th", "playfulness",   0),
    # Icelandic
    ("þetta reddast", "is", "optimism",      1),
    ("gluggaveður",   "is", "wistfulness",   1),
    # Czech
    ("litost",        "cs", "remorse",       1),
    ("průser",        "cs", "trouble",       1),
    # Tagalog
    ("gigil",         "tl", "urge",          1),
    ("lihi",          "tl", "craving",       1),
    # Japanese (expanding)
    ("木漏れ日",        "ja", "radiance",      0),
    ("積ん読",          "ja", "accumulation",  0),
    ("間",              "ja", "pause",         0),
    ("木霊",            "ja", "resonance",     0),
    # Korean (expanding)
    ("빨리빨리",         "ko", "urgency",       0),
    ("흥",              "ko", "elation",       0),
    # German (expanding)
    ("Torschlusspanik",    "de", "panic",       1),
    ("Fingerspitzengefühl","de", "sensitivity", 1),
    ("Fernweh",            "de", "wanderlust",  1),
    ("Kummerspeck",        "de", "consolation", 1),
    # Portuguese (expanding)
    ("jeitinho",      "pt", "flexibility",   1),
    ("desencontro",   "pt", "disconnect",    1),
    # Finnish (expanding)
    ("poronkusema",          "fi", "distance", 1),
    ("hyppytyynytyydytys",   "fi", "delight",  1),
    # Norwegian (expanding)
    ("forelsket",     "no", "infatuation",   1),
    ("pålegg",        "no", "abundance",     1),
    # Italian (expanding)
    ("qualunquismo",       "it", "indifference", 1),
    ("dolce far niente",   "it", "idleness",     1),
    # Spanish (expanding)
    ("querencia",     "es", "refuge",        1),
    ("pundonor",      "es", "dignity",       1),
    # Dutch (expanding)
    ("plichtgevoel",  "nl", "duty",          1),
    # Welsh (expanding)
    ("cynghanedd",    "cy", "harmony",       1),
    # Russian (expanding)
    ("авось",         "ru", "chance",        1),
    ("белые ночи",    "ru", "twilight",      1),
    # Turkish (expanding)
    ("gurbet",        "tr", "alienation",    1),
    ("köy özlemi",    "tr", "homesickness",  1),
    # Urdu
    ("goya",          "ur", "enchantment",   0),
    ("mehfil",        "ur", "gathering",     0),
    # Indonesian
    ("jayus",         "id", "amusement",     1),
    # Catalan
    ("seny",          "ca", "prudence",      1),
    ("rauxa",         "ca", "impulse",       1),
    # Inuktitut
    ("iktsuarpok",    "iu", "anticipation",  0),
]

# ── New controls (same-language, same-domain, exact English translation) ──────
# (word, lang, anchor, mbert_ok)
NEW_CONTROLS = [
    # Arabic
    ("حزن",          "ar", "sadness", 0),
    ("فرح",          "ar", "joy",     0),
    ("خوف",          "ar", "fear",    0),
    # Hindi
    ("उदासी",        "hi", "sadness", 0),
    ("खुशी",         "hi", "joy",     0),
    ("डर",           "hi", "fear",    0),
    # Greek
    ("λύπη",         "el", "sadness", 1),
    ("χαρά",         "el", "joy",     1),
    ("φόβος",        "el", "fear",    1),
    # Swahili
    ("huzuni",       "sw", "sadness", 1),
    ("furaha",       "sw", "joy",     1),
    # Thai
    ("เศร้า",        "th", "sadness", 0),
    ("ดีใจ",         "th", "joy",     0),
    # Icelandic
    ("sorg",         "is", "sadness", 1),
    ("gleði",        "is", "joy",     1),
    # Czech
    ("smutek",       "cs", "sadness", 1),
    ("radost",       "cs", "joy",     1),
    # Tagalog
    ("kalungkutan",  "tl", "sadness", 1),
    ("kaligayahan",  "tl", "joy",     1),
    # Japanese (new controls for new untranslatables)
    ("怒り",          "ja", "anger",   0),
    ("愛情",          "ja", "love",    0),
    # Korean
    ("화",            "ko", "anger",   0),
    # Urdu
    ("غم",           "ur", "sadness", 0),
    ("خوشی",         "ur", "joy",     0),
    # Indonesian
    ("sedih",        "id", "sadness", 1),
    ("senang",       "id", "joy",     1),
    # Catalan
    ("tristesa",     "ca", "sadness", 1),
    ("alegria",      "ca", "joy",     1),
    # Inuktitut
    ("uqiaqtitaa",   "iu", "sadness", 0),
]

# ── Sentences ──────────────────────────────────────────────────────────────────
# (word, lang, sent_idx, sentence)
NEW_SENTENCES = [
    # ── tarab (ar) ────────────────────────────────────────────────────────────
    ("tarab",  "ar", 0, "غنّت المطربة فغمرت الجمهور بالطرب حتى ذرفت الدموع."),
    ("tarab",  "ar", 1, "الطرب الأصيل لا يُعاش إلا حين تتحد الروح مع الموسيقى."),
    ("tarab",  "ar", 2, "شعر المستمعون بالطرب وهم يصغون إلى الأغاني التراثية القديمة."),
    # ── ghurba (ar) ───────────────────────────────────────────────────────────
    ("ghurba", "ar", 0, "يعاني المهاجر من الغربة حين لا يجد من يفهمه في بلاد الاغتراب."),
    ("ghurba", "ar", 1, "الغربة ليست فقط بُعداً جغرافياً بل هي وحشة في الروح."),
    ("ghurba", "ar", 2, "كتب الشاعر عن غربته وحنينه إلى وطنه البعيد."),
    # ── sumud (ar) ────────────────────────────────────────────────────────────
    ("sumud",  "ar", 0, "الصمود سمة أصيلة في الشخصية العربية التي لا تنكسر أمام الشدائد."),
    ("sumud",  "ar", 1, "تمسّك الشعب بأرضه وصموده رغم كل الصعاب."),
    ("sumud",  "ar", 2, "الصمود ليس مجرد مقاومة بل هو تجذّر عميق في الهوية والمكان."),
    # ── jugaad (hi) ───────────────────────────────────────────────────────────
    ("jugaad", "hi", 0, "जुगाड़ भारतीय समाज की वह अनूठी क्षमता है जो कम संसाधनों में भी काम निकाल लेती है।"),
    ("jugaad", "hi", 1, "उसने पुराने पुर्जों से नई मशीन बना दी, यही है असली जुगाड़।"),
    ("jugaad", "hi", 2, "जुगाड़ सिर्फ तकनीक नहीं, यह एक सोच है जो मुश्किल में रास्ता निकालती है।"),
    # ── maya (hi) ─────────────────────────────────────────────────────────────
    ("maya",   "hi", 0, "माया इस संसार का वह भ्रम है जो हमें असली सुख से दूर रखता है।"),
    ("maya",   "hi", 1, "भगवद्गीता में कहा गया है कि सांसारिक माया में फँसकर आत्मा भटक जाती है।"),
    ("maya",   "hi", 2, "उसे अपने धन की माया इतनी थी कि वह परिवार को भूल गया।"),
    # ── lagan (hi) ────────────────────────────────────────────────────────────
    ("lagan",  "hi", 0, "जिसे काम में लगन हो, वह किसी भी मुश्किल को पार कर सकता है।"),
    ("lagan",  "hi", 1, "उसकी संगीत में लगन देखकर गुरु ने उसे अपना शिष्य मान लिया।"),
    ("lagan",  "hi", 2, "बिना लगन के कोई भी कला सीखना असंभव है।"),
    # ── filotimo (el) ─────────────────────────────────────────────────────────
    ("filotimo", "el", 0, "Το φιλότιμο του Έλληνα τον κάνει να βοηθά τον συνάνθρωπό του χωρίς να ζητά τίποτα."),
    ("filotimo", "el", 1, "Ένιωθε το φιλότιμό του να τον σπρώχνει να προστατέψει την οικογένειά του."),
    ("filotimo", "el", 2, "Το φιλότιμο δεν είναι απλώς υπερηφάνεια, είναι ο κώδικας τιμής που ζει ο Έλληνας."),
    # ── meraki (el) ───────────────────────────────────────────────────────────
    ("meraki",   "el", 0, "Μαγείρεψε με μεράκι για ώρες, βάζοντας κάθε σταγόνα αγάπης της στο φαγητό."),
    ("meraki",   "el", 1, "Ο τεχνίτης δούλευε με μεράκι, σαν να έφτιαχνε κάτι για τον ίδιο του τον εαυτό."),
    ("meraki",   "el", 2, "Χωρίς μεράκι η τέχνη γίνεται απλώς δουλειά."),
    # ── kefi (el) ─────────────────────────────────────────────────────────────
    ("kefi",     "el", 0, "Το κέφι μάς έπιασε όλους στο γλέντι και χορέψαμε μέχρι το πρωί."),
    ("kefi",     "el", 1, "Δεν υπάρχει γιορτή χωρίς κέφι, γελοτοποιούς και μουσική."),
    ("kefi",     "el", 2, "Ήταν κεφάτοι όλοι, γεμάτοι κέφι και χαρά."),
    # ── ubuntu (sw) ───────────────────────────────────────────────────────────
    ("ubuntu",   "sw", 0, "Ubuntu inamaanisha kwamba mtu ni mtu kwa sababu ya watu wengine."),
    ("ubuntu",   "sw", 1, "Jamii ilionyesha ubuntu kwa kusaidia familia iliyopoteza nyumba yake."),
    ("ubuntu",   "sw", 2, "Falsafa ya ubuntu inafundisha kwamba tunahitajiana ili tuwe watu kamili."),
    # ── pole (sw) ─────────────────────────────────────────────────────────────
    ("pole",     "sw", 0, "Alisema pole kwa sauti ya upole baada ya kusikia habari mbaya."),
    ("pole",     "sw", 1, "Katika utamaduni wa Kiswahili, kusema pole ni njia ya kuonyesha huruma ya kweli."),
    ("pole",     "sw", 2, "Majirani wote walikuja kusema pole wakati alipopoteza mpendwa wake."),
    # ── kreng-jai (th) ────────────────────────────────────────────────────────
    ("kreng-jai", "th", 0, "เขารู้สึกเกรงใจที่จะขอความช่วยเหลือจากเพื่อนแม้จะต้องการมากก็ตาม"),
    ("kreng-jai", "th", 1, "ความเกรงใจทำให้เธอไม่กล้าปฏิเสธแขกที่มาเยี่ยม"),
    ("kreng-jai", "th", 2, "การเกรงใจผู้อื่นเป็นคุณสมบัติสำคัญในวัฒนธรรมไทย"),
    # ── sanuk (th) ────────────────────────────────────────────────────────────
    ("sanuk",    "th", 0, "คนไทยมักมองหาความสนุกในทุกสิ่งที่ทำ แม้แต่งานหนักก็ต้องมีสนุก"),
    ("sanuk",    "th", 1, "ถ้าไม่สนุกก็ไม่ทำ นั่นคือปรัชญาชีวิตของเขา"),
    ("sanuk",    "th", 2, "ความสนุกไม่ใช่แค่การเล่น แต่เป็นวิธีมองชีวิตของคนไทย"),
    # ── þetta reddast (is) ────────────────────────────────────────────────────
    ("þetta reddast", "is", 0, "Þetta reddast, sagði hann og brosti þegar bíllinn bilaði miðja nótt."),
    ("þetta reddast", "is", 1, "Íslendingar nota orðið þetta reddast til að lýsa þeirri trú að hlutir leysist alltaf upp."),
    ("þetta reddast", "is", 2, "Þó að allt liti út fyrir að fara úrskeiðis, vissi hún að þetta reddast."),
    # ── gluggaveður (is) ──────────────────────────────────────────────────────
    ("gluggaveður", "is", 0, "Það er gluggaveður úti í dag, fallegt að horfa á en of kalt til að fara út."),
    ("gluggaveður", "is", 1, "Hún sat við gluggann og naut gluggaveðursins með heitt kaffi í hendinni."),
    ("gluggaveður", "is", 2, "Veðrið var gluggaveður, og við ákváðum að vera heima og horfa út í staðinn."),
    # ── litost (cs) ───────────────────────────────────────────────────────────
    ("litost",   "cs", 0, "Pocítil lítost, když si uvědomil, jak daleko je od člověka, kterým chtěl být."),
    ("litost",   "cs", 1, "Lítost není jen lítost, je to stud smíchaný s touhou po odvetě."),
    ("litost",   "cs", 2, "Milan Kundera popsal lítost jako typicky českou emoci plnou sebepohrdání."),
    # ── průser (cs) ───────────────────────────────────────────────────────────
    ("průser",   "cs", 0, "To je průser, řekl si, když zjistil, že zapomněl pas doma."),
    ("průser",   "cs", 1, "Celý den byl jeden průser za druhým a on nevěděl, kde dříve hasit."),
    ("průser",   "cs", 2, "Průser se nedá přeložit do angličtiny, je to trochu problém, trochu osud."),
    # ── gigil (tl) ────────────────────────────────────────────────────────────
    ("gigil",    "tl", 0, "Nararamdaman niya ang gigil tuwing nakikita niya ang kanyang pamangkin na kahit isang sandali ay hindi mapigilan ang pagkurot sa pisngi nito."),
    ("gigil",    "tl", 1, "Ang gigil ay ang hindi mapigilan na pagnanais na yakapin ang isang bagay na masyadong kacute."),
    ("gigil",    "tl", 2, "Sumabog ang gigil niya nang makita ang maliit na tuta na natutulog."),
    # ── lihi (tl) ─────────────────────────────────────────────────────────────
    ("lihi",     "tl", 0, "Naniniwala ang aking lola na ang lihi ng ina ay makikita sa hitsura ng kanyang anak."),
    ("lihi",     "tl", 1, "Sinabi ng manggagamot na wala sa agham ang lihi, ngunit patuloy itong pinaniwalaan ng mga Pilipino."),
    ("lihi",     "tl", 2, "Ang lihi ay isang malalim na paniniwala sa kultura ng mga Pilipino tungkol sa kapangyarihan ng pagnanasa ng buntis."),
    # ── 木漏れ日 (ja) ─────────────────────────────────────────────────────────
    ("木漏れ日",  "ja", 0, "木漏れ日が森の中に差し込み、地面に美しい光の模様を描いていた。"),
    ("木漏れ日",  "ja", 1, "午後の木漏れ日の中で、彼女はベンチに座って本を読んでいた。"),
    ("木漏れ日",  "ja", 2, "春の公園で木漏れ日に包まれながら、静かな時間を過ごした。"),
    # ── 積ん読 (ja) ───────────────────────────────────────────────────────────
    ("積ん読",    "ja", 0, "彼の部屋は積ん読された本で溢れていて、足の踏み場もなかった。"),
    ("積ん読",    "ja", 1, "積ん読はいつか読もうという希望の山でもある。"),
    ("積ん読",    "ja", 2, "本屋に行くたびに積ん読が増えていくが、それでも買わずにはいられない。"),
    # ── 間 (ja) ───────────────────────────────────────────────────────────────
    ("間",        "ja", 0, "日本の音楽では、音と音の間が演奏と同じくらい重要だと言われる。"),
    ("間",        "ja", 1, "茶室の設計において、間の取り方が空間全体の雰囲気を決める。"),
    ("間",        "ja", 2, "彼の話には絶妙な間があり、それが言葉に深みを与えていた。"),
    # ── 木霊 (ja) ─────────────────────────────────────────────────────────────
    ("木霊",      "ja", 0, "山の中で叫ぶと、木霊が返ってきて、まるで森が応えているようだった。"),
    ("木霊",      "ja", 1, "古い伝説では、木霊は古木に宿る精霊であると伝えられていた。"),
    ("木霊",      "ja", 2, "彼の声は谷に響き、木霊となって何度も繰り返された。"),
    # ── 빨리빨리 (ko) ──────────────────────────────────────────────────────────
    ("빨리빨리",  "ko", 0, "한국의 빨리빨리 문화는 세계에서 가장 빠른 인터넷 속도와 무관하지 않다."),
    ("빨리빨리",  "ko", 1, "그는 빨리빨리 성격 때문에 항상 첫 번째로 줄을 서고 첫 번째로 주문했다."),
    ("빨리빨리",  "ko", 2, "빨리빨리는 단순한 성격이 아니라 한국인의 생활방식 전체를 반영하는 문화다."),
    # ── 흥 (ko) ───────────────────────────────────────────────────────────────
    ("흥",        "ko", 0, "음악이 시작되자 흥이 오른 사람들이 하나둘씩 일어나 춤을 추기 시작했다."),
    ("흥",        "ko", 1, "그는 흥이 많은 사람이라 어디서든 분위기를 띄웠다."),
    ("흥",        "ko", 2, "명절이 되면 온 가족이 모여 흥겨운 시간을 보냈다."),
    # ── Torschlusspanik (de) ──────────────────────────────────────────────────
    ("Torschlusspanik", "de", 0, "Mit vierzig überkam ihn die Torschlusspanik, und er begann alles in Frage zu stellen."),
    ("Torschlusspanik", "de", 1, "Die Torschlusspanik trieb sie dazu, überstürzt eine Entscheidung zu treffen."),
    ("Torschlusspanik", "de", 2, "Torschlusspanik ist das Gefühl, dass sich eine Gelegenheit für immer schließt."),
    # ── Fingerspitzengefühl (de) ──────────────────────────────────────────────
    ("Fingerspitzengefühl", "de", 0, "In dieser heiklen Situation war echtes Fingerspitzengefühl gefragt."),
    ("Fingerspitzengefühl", "de", 1, "Der Diplomat bewies Fingerspitzengefühl, als er die Verhandlungen führte."),
    ("Fingerspitzengefühl", "de", 2, "Fingerspitzengefühl bedeutet, genau zu spüren, was eine Situation erfordert."),
    # ── Fernweh (de) ──────────────────────────────────────────────────────────
    ("Fernweh",     "de", 0, "Das Fernweh trieb ihn jedes Jahr in ein neues, unbekanntes Land."),
    ("Fernweh",     "de", 1, "Sie litt an chronischem Fernweh und träumte immer von fernen Orten."),
    ("Fernweh",     "de", 2, "Fernweh ist mehr als Reiselust; es ist eine tiefe Sehnsucht nach der Weite der Welt."),
    # ── Kummerspeck (de) ──────────────────────────────────────────────────────
    ("Kummerspeck", "de", 0, "Nach der Trennung hatte sie ein paar Kilo Kummerspeck zugelegt."),
    ("Kummerspeck", "de", 1, "Kummerspeck ist das Gewicht, das man durch emotionales Essen in schweren Zeiten zunimmt."),
    ("Kummerspeck", "de", 2, "Er bekämpfte den Kummerspeck mit langen Spaziergängen statt mit mehr Schokolade."),
    # ── jeitinho (pt) ─────────────────────────────────────────────────────────
    ("jeitinho",    "pt", 0, "Com jeitinho brasileiro, ele conseguiu resolver o problema sem precisar de documentos."),
    ("jeitinho",    "pt", 1, "O jeitinho é aquela habilidade tipicamente brasileira de encontrar um caminho alternativo."),
    ("jeitinho",    "pt", 2, "Sem jeitinho, muita coisa no Brasil simplesmente não funcionaria."),
    # ── desencontro (pt) ──────────────────────────────────────────────────────
    ("desencontro", "pt", 0, "Foi um grande desencontro: ele chegou quando ela já tinha ido embora."),
    ("desencontro", "pt", 1, "O desencontro entre os dois foi uma das grandes tragédias da história deles."),
    ("desencontro", "pt", 2, "A vida é feita de encontros e desencontros que às vezes nunca se resolvem."),
    # ── poronkusema (fi) ──────────────────────────────────────────────────────
    ("poronkusema", "fi", 0, "Suomalaisessa kansanperinteessä poronkusema on vanha matkan mittayksikkö."),
    ("poronkusema", "fi", 1, "Matkaa mitattiin ennen poronkusemissa, koska se kuvasti todellista kulkuetäisyyttä."),
    ("poronkusema", "fi", 2, "Poronkusema on noin 7,5 kilometriä, se matka jonka poro jaksaa kulkea virtsaamatta."),
    # ── hyppytyynytyydytys (fi) ───────────────────────────────────────────────
    ("hyppytyynytyydytys", "fi", 0, "Hän tunsi täydellisen hyppytyynytyydytyksen hypätessään pehmeälle tyynylle."),
    ("hyppytyynytyydytys", "fi", 1, "Hyppytyynytyydytys kuvaa sitä erityistä nautintoa, kun hyppää pehmeään istuimeen."),
    ("hyppytyynytyydytys", "fi", 2, "Suomen kielessä on sanoja kuvaamaan tunteita, joita muissa kielissä ei ole, kuten hyppytyynytyydytys."),
    # ── forelsket (no) ────────────────────────────────────────────────────────
    ("forelsket",   "no", 0, "Han var forelsket og gikk rundt med et smil som ikke ville forsvinne."),
    ("forelsket",   "no", 1, "Å være forelsket er en av livets vakreste og mest forvirrende følelser."),
    ("forelsket",   "no", 2, "Hun hadde vært forelsket i ham siden de møttes for første gang på biblioteket."),
    # ── pålegg (no) ───────────────────────────────────────────────────────────
    ("pålegg",      "no", 0, "Nordmenn er kjent for sin kjærlighet til pålegg, som kan være alt fra brunost til kaviar på tube."),
    ("pålegg",      "no", 1, "Han la nøye pålegg på brødskivene og la dem i matpakken med stor omhu."),
    ("pålegg",      "no", 2, "Pålegg er mer enn bare mat; det er en del av den norske identiteten."),
    # ── qualunquismo (it) ─────────────────────────────────────────────────────
    ("qualunquismo","it", 0, "Il qualunquismo dilagante rende difficile costruire una vera partecipazione civile."),
    ("qualunquismo","it", 1, "Non è scetticismo, è qualunquismo: non gli importa di niente e di nessuno."),
    ("qualunquismo","it", 2, "Il qualunquismo è quella tendenza a disinteressarsi della politica in modo cinico."),
    # ── dolce far niente (it) ─────────────────────────────────────────────────
    ("dolce far niente","it", 0, "L'estate italiana è fatta di dolce far niente: stare al sole senza pensieri."),
    ("dolce far niente","it", 1, "Lui praticava l'arte del dolce far niente con una maestria invidiabile."),
    ("dolce far niente","it", 2, "Il dolce far niente non è pigrizia; è la capacità di godere il momento presente."),
    # ── querencia (es) ────────────────────────────────────────────────────────
    ("querencia",   "es", 0, "El torero volvió a su querencia en el ruedo, ese lugar donde se sentía fuerte."),
    ("querencia",   "es", 1, "Cada persona tiene su querencia, ese rincón del mundo donde el alma descansa."),
    ("querencia",   "es", 2, "La querencia es el lugar adonde siempre queremos volver cuando estamos perdidos."),
    # ── pundonor (es) ─────────────────────────────────────────────────────────
    ("pundonor",    "es", 0, "El pundonor lo obligó a disculparse aunque no creía haber cometido ningún error."),
    ("pundonor",    "es", 1, "Actuó movido por el pundonor, sin importarle las consecuencias."),
    ("pundonor",    "es", 2, "El pundonor es ese código interno de honor que guía a alguien más allá de la razón."),
    # ── plichtgevoel (nl) ─────────────────────────────────────────────────────
    ("plichtgevoel","nl", 0, "Zijn sterke plichtgevoel dwong hem te blijven, ook al wilde hij weg."),
    ("plichtgevoel","nl", 1, "Ze handelde uit plichtgevoel, niet uit liefde, en dat was voelbaar."),
    ("plichtgevoel","nl", 2, "Plichtgevoel is diep geworteld in de Nederlandse calvinistische cultuur."),
    # ── cynghanedd (cy) ───────────────────────────────────────────────────────
    ("cynghanedd",  "cy", 0, "Mae cynghanedd yn system o odlau mewnol a chytseiniaid sy'n unigryw i farddoniaeth Gymraeg."),
    ("cynghanedd",  "cy", 1, "Treuliodd flynyddoedd yn dysgu cynghanedd cyn meistrio'r grefft."),
    ("cynghanedd",  "cy", 2, "Nid oes cyffelyb i gynghanedd mewn unrhyw iaith arall yn y byd."),
    # ── авось (ru) ────────────────────────────────────────────────────────────
    ("авось",       "ru", 0, "Он надеялся на авось и не стал брать зонт, хотя небо было хмурым."),
    ("авось",       "ru", 1, "Авось пронесёт — типичная русская надежда на удачу без особых усилий."),
    ("авось",       "ru", 2, "Авось — это не просто слово, это целая философия отношения к судьбе."),
    # ── белые ночи (ru) ───────────────────────────────────────────────────────
    ("белые ночи",  "ru", 0, "В Петербурге белые ночи создают ощущение нескончаемого вечера."),
    ("белые ночи",  "ru", 1, "Во время белых ночей люди гуляют до рассвета, не замечая времени."),
    ("белые ночи",  "ru", 2, "Белые ночи — это особое состояние природы и души одновременно."),
    # ── gurbet (tr) ───────────────────────────────────────────────────────────
    ("gurbet",      "tr", 0, "Gurbet acısı, vatandan uzakta geçirilen her geceyle biraz daha derinleşir."),
    ("gurbet",      "tr", 1, "Gurbette olmak sadece fiziksel bir uzaklık değil, ruhun yalnızlığıdır."),
    ("gurbet",      "tr", 2, "Türk halk müziğinde gurbet teması sıklıkla işlenir."),
    # ── köy özlemi (tr) ───────────────────────────────────────────────────────
    ("köy özlemi",  "tr", 0, "Şehre göç edenler köy özlemini hiçbir zaman tam olarak geçiremez."),
    ("köy özlemi",  "tr", 1, "Köy özlemi sadece bir yer değil, bir yaşam biçimine duyulan özlemdir."),
    ("köy özlemi",  "tr", 2, "Babaannesinin köy özlemi yıllarca sürdü ve onu her gün biraz daha hüzünlendirdi."),
    # ── goya (ur) ─────────────────────────────────────────────────────────────
    ("goya",        "ur", 0, "اس کہانی میں گویا کی کیفیت تھی، جیسے سب کچھ سچ ہو رہا ہو۔"),
    ("goya",        "ur", 1, "اچھا ادب گویا پیدا کرتا ہے، قاری کو کہانی کے اندر لے جاتا ہے۔"),
    ("goya",        "ur", 2, "شاعری میں گویا کا جادو یہ ہے کہ غیر حقیقی بھی حقیقی لگنے لگتا ہے۔"),
    # ── mehfil (ur) ───────────────────────────────────────────────────────────
    ("mehfil",      "ur", 0, "آج کی محفل میں غزل گانے والے کی آواز نے سب کو مسحور کر دیا۔"),
    ("mehfil",      "ur", 1, "محفل کا ماحول ایسا تھا کہ کوئی جانا نہیں چاہتا تھا۔"),
    ("mehfil",      "ur", 2, "ادبی محفلیں پاکستانی ثقافت کا ایک اہم حصہ ہیں۔"),
    # ── jayus (id) ────────────────────────────────────────────────────────────
    ("jayus",       "id", 0, "Leluconnya begitu jayus sehingga semua orang malah tertawa karena tidak lucunya."),
    ("jayus",       "id", 1, "Jayus adalah jenis humor khas Indonesia yang membuat orang tertawa karena candaannya terlalu datar."),
    ("jayus",       "id", 2, "Dia terkenal dengan jokes jayusnya yang justru membuat suasana lebih cair."),
    # ── seny (ca) ─────────────────────────────────────────────────────────────
    ("seny",        "ca", 0, "El seny és una virtut catalana que combina la raó, el pragmatisme i el sentit comú."),
    ("seny",        "ca", 1, "Va prendre la decisió amb seny, sense deixar-se portar per les emocions."),
    ("seny",        "ca", 2, "El seny és l'equilibri entre el cor i la ment que els catalans valoren molt."),
    # ── rauxa (ca) ────────────────────────────────────────────────────────────
    ("rauxa",       "ca", 0, "Sovint, la rauxa és la que fa avançar la societat quan el seny no gosa."),
    ("rauxa",       "ca", 1, "Va actuar amb rauxa i va fer allò que ningú s'esperava."),
    ("rauxa",       "ca", 2, "La tensió entre seny i rauxa defineix bona part del caràcter català."),
    # ── iktsuarpok (iu) ───────────────────────────────────────────────────────
    ("iktsuarpok",  "iu", 0, "Iktsuarpok is that restless feeling of going outside again and again to check if someone is coming."),
    ("iktsuarpok",  "iu", 1, "She felt iktsuarpok all afternoon, checking the door every few minutes for her friend's arrival."),
    ("iktsuarpok",  "iu", 2, "The Inuit concept of iktsuarpok captures perfectly the anxious anticipation before a guest arrives."),

    # ── Controls ──────────────────────────────────────────────────────────────
    # Arabic controls
    ("حزن",         "ar", 0, "شعر بحزن عميق عندما سمع خبر وفاة صديقه."),
    ("حزن",         "ar", 1, "الحزن يملأ قلبه كلما تذكر أيام طفولته السعيدة."),
    ("حزن",         "ar", 2, "كان وجهه يعكس الحزن بشكل واضح لا يمكن إخفاؤه."),
    ("فرح",         "ar", 0, "ملأ الفرح قلبها يوم زفافها الجميل."),
    ("فرح",         "ar", 1, "الأطفال يعبّرون عن فرحهم بالضحك والقفز."),
    ("فرح",         "ar", 2, "لا شيء يضاهي فرح الأم حين ترى أبناءها يكبرون بصحة."),
    ("خوف",         "ar", 0, "اعترى الخوف كل من كان في المبنى حين سمعوا صوت الانفجار."),
    ("خوف",         "ar", 1, "الخوف من الفشل أحياناً يمنع الإنسان من المحاولة."),
    ("خوف",         "ar", 2, "شعر بالخوف الشديد حين رأى الثعبان أمامه فجأة."),
    # Hindi controls
    ("उदासी",       "hi", 0, "परीक्षा में असफल होने की उदासी ने उसे कई दिनों तक घेरे रखी।"),
    ("उदासी",       "hi", 1, "दोस्त के जाने की उदासी उसके चेहरे पर साफ नजर आ रही थी।"),
    ("उदासी",       "hi", 2, "बारिश की बूंदें और उदासी का एक अनोखा रिश्ता होता है।"),
    ("खुशी",        "hi", 0, "बच्चे के जन्म की खुशी ने पूरे परिवार को भर दिया।"),
    ("खुशी",        "hi", 1, "छोटी-छोटी बातों में खुशी ढूंढना ही असली जीवन है।"),
    ("खुशी",        "hi", 2, "उसकी आँखों में खुशी थी जो शब्दों से बयाँ नहीं हो सकती थी।"),
    ("डर",          "hi", 0, "अँधेरे में डर लगना बचपन में बहुत आम होता है।"),
    ("डर",          "hi", 1, "परीक्षा से पहले का डर उसे रात भर सोने नहीं देता था।"),
    ("डर",          "hi", 2, "डर और साहस एक ही सिक्के के दो पहलू हैं।"),
    # Greek controls
    ("λύπη",        "el", 0, "Η λύπη στα μάτια της δεν κρυβόταν παρά τα χαμόγελα."),
    ("λύπη",        "el", 1, "Ένιωσε βαθιά λύπη όταν έφυγε η γιαγιά του."),
    ("λύπη",        "el", 2, "Η λύπη είναι μέρος της ζωής και μαθαίνει τον άνθρωπο να εκτιμά τη χαρά."),
    ("χαρά",        "el", 0, "Η χαρά του παιδιού μολύνει όλους γύρω του."),
    ("χαρά",        "el", 1, "Ένιωσε αληθινή χαρά όταν είδε τους φίλους του ξανά."),
    ("χαρά",        "el", 2, "Η χαρά της νίκης ήταν αξεπέραστη."),
    ("φόβος",       "el", 0, "Ο φόβος του σκοταδιού τον ακολουθούσε από παιδί."),
    ("φόβος",       "el", 1, "Ο φόβος είναι ένστικτο που μας προστατεύει."),
    ("φόβος",       "el", 2, "Πάλεψε με τον φόβο του και ανέβηκε στη σκηνή."),
    # Swahili controls
    ("huzuni",      "sw", 0, "Huzuni yake ilidhihirika usoni mwake punde tu alipopata habari mbaya."),
    ("huzuni",      "sw", 1, "Huzuni ni hali ya moyo inayokuja wakati wa msiba au hasara kubwa."),
    ("huzuni",      "sw", 2, "Ingawa alijaribu kuficha huzuni yake, macho yake yalimfichua."),
    ("furaha",      "sw", 0, "Furaha yake haikuwa na mipaka alipopata mtoto wa kwanza."),
    ("furaha",      "sw", 1, "Furaha ya harusi ilienea kwa familia nzima."),
    ("furaha",      "sw", 2, "Watoto wadogo daima wanaonyesha furaha ya kweli bila kuficha chochote."),
    # Thai controls
    ("เศร้า",       "th", 0, "เธอรู้สึกเศร้ามากเมื่อได้ยินข่าวการจากไปของเพื่อนเก่า"),
    ("เศร้า",       "th", 1, "ความเศร้าเป็นส่วนหนึ่งของชีวิตที่ทุกคนต้องผ่านพ้น"),
    ("เศร้า",       "th", 2, "ดนตรีบางเพลงสามารถทำให้รู้สึกเศร้าได้โดยไม่รู้ตัว"),
    ("ดีใจ",        "th", 0, "เธอดีใจมากเมื่อได้รับข่าวดีจากที่ทำงาน"),
    ("ดีใจ",        "th", 1, "เด็กๆ ดีใจมากเมื่อรู้ว่าจะได้ไปเที่ยว"),
    ("ดีใจ",        "th", 2, "ดีใจที่ได้พบเพื่อนเก่าหลังจากหลายปีที่ไม่ได้เจอกัน"),
    # Icelandic controls
    ("sorg",        "is", 0, "Sorg fylgdi honum í mörg ár eftir andlát móður sinnar."),
    ("sorg",        "is", 1, "Sorg er hluti af lífi og man kennir okkur að meta gleðina."),
    ("sorg",        "is", 2, "Hún greip sorgina í brjósti og lét tárið renna niður kinnar."),
    ("gleði",       "is", 0, "Gleðin í augum barnanna var svo ánægjuleg að sjá."),
    ("gleði",       "is", 1, "Gleði fylgir oft þeim sem þakka fyrir lítið."),
    ("gleði",       "is", 2, "Þeir dönsuðu af gleði þegar þeir fengu fréttirnar."),
    # Czech controls
    ("smutek",      "cs", 0, "Smutek byl v jeho očích jasně viditelný navzdory úsměvu."),
    ("smutek",      "cs", 1, "Smutek po ztrátě milované osoby trvá dlouho."),
    ("smutek",      "cs", 2, "Hudba dokáže přinést smutek i radost zároveň."),
    ("radost",      "cs", 0, "Radost v očích dítěte je nakažlivá pro každého kolem."),
    ("radost",      "cs", 1, "Cítil radost, jakou nezažil roky."),
    ("radost",      "cs", 2, "Malé věci přinášejí největší radost."),
    # Tagalog controls
    ("kalungkutan", "tl", 0, "Ang kanyang kalungkutan ay kitang-kita sa kanyang mga mata pagkatapos ng trahedya."),
    ("kalungkutan", "tl", 1, "Ang kalungkutan ay isang natural na reaksyon sa pagkawala ng mahal sa buhay."),
    ("kalungkutan", "tl", 2, "Kahit subukan niyang itago, ang kalungkutan ay lumabas sa kanyang boses."),
    ("kaligayahan", "tl", 0, "Ang kaligayahan ng bata ay nakita sa kanyang ngiti habang naglalaro."),
    ("kaligayahan", "tl", 1, "Ang tunay na kaligayahan ay hindi nakasalalay sa yaman kundi sa pagmamahal."),
    ("kaligayahan", "tl", 2, "Nagdala ng kaligayahan ang balita ng kanilang tagumpay sa buong pamilya."),
    # Japanese new controls
    ("怒り",         "ja", 0, "不公平な扱いに対して、彼の怒りは当然だった。"),
    ("怒り",         "ja", 1, "怒りを感じた時、深呼吸して冷静になろうとした。"),
    ("怒り",         "ja", 2, "子どもたちへの不当な仕打ちを見て、怒りがこみ上げてきた。"),
    ("愛情",         "ja", 0, "彼女は家族への愛情を言葉ではなく行動で示した。"),
    ("愛情",         "ja", 1, "愛情深い育て方が子どもの自信を育む。"),
    ("愛情",         "ja", 2, "長年の愛情が二人を結びつけていた。"),
    # Korean new controls
    ("화",           "ko", 0, "불공평한 결과에 화가 난 그는 바로 항의했다."),
    ("화",           "ko", 1, "화를 참기 어려울 때는 잠시 자리를 피하는 것이 좋다."),
    ("화",           "ko", 2, "오해로 인해 생긴 화는 솔직한 대화로 풀 수 있다."),
    # Urdu controls
    ("غم",           "ur", 0, "اس کی آنکھوں میں غم کی گہری لکیریں تھیں۔"),
    ("غم",           "ur", 1, "غم کا مداوا صرف وقت کر سکتا ہے۔"),
    ("غم",           "ur", 2, "دوست کے جانے کا غم مہینوں تک اسے پریشان کرتا رہا۔"),
    ("خوشی",         "ur", 0, "بچے کی پیدائش کی خوشی نے پورے گھر کو روشن کر دیا۔"),
    ("خوشی",         "ur", 1, "چھوٹی چھوٹی باتوں میں خوشی تلاش کرنا ایک ہنر ہے۔"),
    ("خوشی",         "ur", 2, "اس کی آنکھوں میں خوشی کی چمک دیکھ کر دل خوش ہوا۔"),
    # Indonesian controls
    ("sedih",        "id", 0, "Dia merasa sangat sedih ketika mendengar kabar duka dari kampung."),
    ("sedih",        "id", 1, "Kesedihan itu tampak jelas dari matanya yang sembab."),
    ("sedih",        "id", 2, "Musik tertentu bisa membuat orang merasa sedih tanpa alasan yang jelas."),
    ("senang",       "id", 0, "Anak-anak itu terlihat sangat senang bermain di taman."),
    ("senang",       "id", 1, "Ia merasa senang dan lega setelah ujian akhirnya selesai."),
    ("senang",       "id", 2, "Kesenangan sejati berasal dari berbagi dengan orang lain."),
    # Catalan controls
    ("tristesa",     "ca", 0, "La tristesa en els seus ulls no podia amagar-se malgrat el seu somriure."),
    ("tristesa",     "ca", 1, "La tristesa per la pèrdua d'un amic és profunda i duradora."),
    ("tristesa",     "ca", 2, "La música pot evocar tristesa o alegria sense necessitat de paraules."),
    ("alegria",      "ca", 0, "L'alegria dels nens en veure la neu era contagiosa."),
    ("alegria",      "ca", 1, "Va sentir una alegria genuïna quan va retrobar els seus amics."),
    ("alegria",      "ca", 2, "L'alegria de viure es nota en les coses petites del dia a dia."),
    # Inuktitut control
    ("uqiaqtitaa",   "iu", 0, "The feeling of uqiaqtitaa came over him when he received the sad news."),
    ("uqiaqtitaa",   "iu", 1, "She experienced uqiaqtitaa deeply after losing her grandmother."),
    ("uqiaqtitaa",   "iu", 2, "Uqiaqtitaa, the Inuktitut word for sadness, carries a weight that goes beyond simple unhappiness."),
]

# ── New anchor sentences ──────────────────────────────────────────────────────
NEW_ANCHOR_SENTENCES = [
    ("ecstasy",       "The music filled her with a sense of pure ecstasy she had never felt before."),
    ("estrangement",  "He felt a deep estrangement from the place he once called home."),
    ("steadfastness", "Her steadfastness in the face of adversity inspired everyone around her."),
    ("ingenuity",     "He solved the problem with remarkable ingenuity, using only what was at hand."),
    ("illusion",      "She finally saw through the illusion and confronted reality."),
    ("devotion",      "His total devotion to the craft left no time for anything else."),
    ("honor",         "She acted out of honor even when no one was watching."),
    ("passion",       "He put every ounce of passion into his work."),
    ("festivity",     "The festivity of the evening carried everyone along with it."),
    ("solidarity",    "They stood together in solidarity, refusing to be divided."),
    ("sympathy",      "She offered her sympathy quietly, with a simple hand on the shoulder."),
    ("deference",     "He spoke with deference, careful not to impose his own needs."),
    ("playfulness",   "There was a sense of playfulness in everything she did."),
    ("optimism",      "His optimism was unshakeable even in difficult times."),
    ("wistfulness",   "She gazed out the window with a look of quiet wistfulness."),
    ("remorse",       "He felt deep remorse for the hurt he had caused."),
    ("trouble",       "He realized he was in serious trouble the moment he walked in."),
    ("urge",          "She felt an irresistible urge to reach out and hold the tiny creature."),
    ("craving",       "She had a sudden craving for her grandmother's cooking."),
    ("radiance",      "Sunlight filtered through the leaves, casting radiance across the path."),
    ("accumulation",  "He looked at the accumulation of unread books with both pride and guilt."),
    ("pause",         "There was a meaningful pause before he answered."),
    ("resonance",     "Her words had a resonance that lingered long after she finished speaking."),
    ("urgency",       "The urgency in his voice made everyone stop and listen."),
    ("elation",       "A wave of elation swept through the crowd when the announcement was made."),
    ("panic",         "Panic set in when she realized the deadline had passed."),
    ("sensitivity",   "He handled the situation with extraordinary sensitivity."),
    ("wanderlust",    "A deep wanderlust had driven her across three continents."),
    ("consolation",   "She found consolation in cooking when everything else felt out of control."),
    ("flexibility",   "His flexibility in difficult situations always found a way through."),
    ("disconnect",    "There was an unfortunate disconnect between their schedules that kept them apart."),
    ("distance",      "The distance between the two villages was measured in ancient walking terms."),
    ("delight",       "She sank into the cushion with a small sound of delight."),
    ("infatuation",   "She was deep in infatuation, seeing the world in a new light."),
    ("abundance",     "The kitchen table was piled high with an abundance of toppings."),
    ("indifference",  "His indifference to politics frustrated those who wanted his engagement."),
    ("idleness",      "She embraced the idleness of a long summer afternoon with no regrets."),
    ("refuge",        "The mountains were her refuge, the one place she always felt safe."),
    ("dignity",       "He defended his dignity with quiet but firm determination."),
    ("duty",          "She acted from a strong sense of duty rather than personal desire."),
    ("harmony",       "The poetry demonstrated a complex internal harmony unique to Welsh verse."),
    ("chance",        "He left it to chance, trusting that things would somehow work out."),
    ("twilight",      "The long summer twilight made the city feel suspended in time."),
    ("alienation",    "Living abroad, she felt a persistent alienation that never quite left."),
    ("homesickness",  "He was overwhelmed by homesickness whenever he smelled that particular bread."),
    ("enchantment",   "The storyteller cast an enchantment over the audience, making everything seem real."),
    ("gathering",     "It was a gathering of old friends, music, and poetry late into the night."),
    ("amusement",     "The joke was so bad it provoked amusement precisely because of how unfunny it was."),
    ("prudence",      "She exercised prudence in her decisions, weighing every option carefully."),
    ("impulse",       "He acted on impulse and immediately regretted it."),
    ("anticipation",  "She could not contain her anticipation as she waited for the guest to arrive."),
    # Controls reuse already-existing anchors (sadness, joy, fear, anger, love)
]


# ── CSV helpers ───────────────────────────────────────────────────────────────

def load_existing_words(path: str) -> set[tuple]:
    """Return set of (word, lang) already in words.csv."""
    existing = set()
    if not os.path.exists(path):
        return existing
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            existing.add((row["word"], row["lang"]))
    return existing


def load_existing_sentences(path: str) -> set[tuple]:
    """Return set of (word, lang, sent_idx) already in sentences.csv."""
    existing = set()
    if not os.path.exists(path):
        return existing
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            existing.add((row["word"], row["lang"], int(row["sent_idx"])))
    return existing


def load_existing_anchors(path: str) -> set[str]:
    """Return set of anchor words already in anchor_sentences.csv."""
    existing = set()
    if not os.path.exists(path):
        return existing
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            existing.add(row["anchor"])
    return existing


def append_words(path: str, new_entries: list[tuple], existing: set[tuple],
                 dry_run: bool) -> int:
    added = 0
    rows = [(w, l, a, cat, ok) for (w, l, a, ok) in new_entries
            for cat in ["untranslatable"]]  # handled below
    # Reformat: new_entries = (word, lang, anchor, mbert_ok)
    to_add = [(w, l, a, ok) for (w, l, a, ok) in new_entries
              if (w, l) not in existing]
    if not to_add:
        return 0
    if not dry_run:
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for w, l, a, ok in to_add:
                # Determine category from which list it came from
                cat = "untranslatable"
                writer.writerow([w, l, a, cat, ok])
                added += 1
    else:
        added = len(to_add)
    return added


def append_words_typed(path: str, unt_entries: list[tuple],
                       ctrl_entries: list[tuple], existing: set[tuple],
                       dry_run: bool) -> int:
    added = 0
    entries = ([(w, l, a, "untranslatable", ok) for w, l, a, ok in unt_entries] +
               [(w, l, a, "control",         ok) for w, l, a, ok in ctrl_entries])
    to_add = [(w, l, a, cat, ok) for w, l, a, cat, ok in entries
              if (w, l) not in existing]
    if not to_add:
        return 0
    if not dry_run:
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for row in to_add:
                writer.writerow(row)
                added += 1
    else:
        added = len(to_add)
    return added


def append_sentences(path: str, new_sents: list[tuple],
                     existing: set[tuple], dry_run: bool) -> int:
    to_add = [(w, l, i, s) for (w, l, i, s) in new_sents
              if (w, l, i) not in existing]
    if not to_add:
        return 0
    if not dry_run:
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for w, l, i, s in to_add:
                writer.writerow([w, l, i, s])
    return len(to_add)


def append_anchors(path: str, new_anchors: list[tuple],
                   existing: set[str], dry_run: bool) -> int:
    to_add = [(a, s) for (a, s) in new_anchors if a not in existing]
    if not to_add:
        return 0
    if not dry_run:
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for a, s in to_add:
                writer.writerow([a, s])
    return len(to_add)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Expand dataset from 50 to 101 untranslatables.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print counts of rows to add; do not write files.")
    args = parser.parse_args()

    words_path   = os.path.join(DATA_DIR, "words.csv")
    sents_path   = os.path.join(DATA_DIR, "sentences.csv")
    anchors_path = os.path.join(DATA_DIR, "anchor_sentences.csv")

    for p in [words_path, sents_path, anchors_path]:
        if not os.path.exists(p):
            print(f"ERROR: {p} not found. Run src/build_dataset.py first.")
            return

    existing_words   = load_existing_words(words_path)
    existing_sents   = load_existing_sentences(sents_path)
    existing_anchors = load_existing_anchors(anchors_path)

    print(f"Existing words:    {len(existing_words)}")
    print(f"Existing sentences:{len(existing_sents)}")
    print(f"Existing anchors:  {len(existing_anchors)}")
    print()

    n_words = append_words_typed(words_path, NEW_UNTRANSLATABLES, NEW_CONTROLS,
                                  existing_words, args.dry_run)
    n_sents = append_sentences(sents_path, NEW_SENTENCES, existing_sents, args.dry_run)
    n_anchors = append_anchors(anchors_path, NEW_ANCHOR_SENTENCES,
                                existing_anchors, args.dry_run)

    action = "Would add" if args.dry_run else "Added"
    print(f"{action} {n_words} new word rows to words.csv")
    print(f"{action} {n_sents} new sentence rows to sentences.csv")
    print(f"{action} {n_anchors} new anchor rows to anchor_sentences.csv")

    if args.dry_run:
        print("\n--dry-run: no files written.")
    else:
        # Verify
        new_existing = load_existing_words(words_path)
        unt_total = sum(1 for (w, l) in new_existing
                        if any(w == r[0] and l == r[1]
                               for r in NEW_UNTRANSLATABLES))
        print(f"\nwords.csv now has {len(new_existing)} total entries.")
        print("Done.")


if __name__ == "__main__":
    main()
