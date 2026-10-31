"""
Build data/register_words.csv and data/register_sentences.csv.

Register-marking words (honorifics, formality levels) are similarly
sequence-level configurational phenomena to culturally untranslatable words.
Prediction (litm-1 run2): if cultural info is special, register words should
show a FLAT Δ_L profile rather than the bipartite U-shape.

Languages chosen for typological diversity and good script coverage:
  ja (Japanese), ko (Korean), de (German), fr (French), th (Thai), id (Indonesian)

Each word paired with its English anchor (formal speech level / marker type).
3 native-language sentences per word.

Run:
    python src/build_register_controls.py

Outputs:
  data/register_words.csv     — word, lang, anchor, category
  data/register_sentences.csv — word, lang, sent_idx, sentence
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORDS_OUT = ROOT / "data" / "register_words.csv"
SENTS_OUT = ROOT / "data" / "register_sentences.csv"

# (word, lang, anchor)  category is always "register"
WORDS = [
    # Japanese — formal vs. plain pairs
    ("敬語",     "ja", "honorific language"),
    ("タメ口",   "ja", "casual speech"),
    ("謙譲語",   "ja", "humble language"),
    ("丁寧語",   "ja", "polite language"),
    # Korean — speech level markers
    ("존댓말",   "ko", "formal speech"),
    ("반말",     "ko", "informal speech"),
    ("경어",     "ko", "honorific"),
    # German — pronoun-indexed register
    ("siezen",   "de", "formal address"),
    ("duzen",    "de", "informal address"),
    # French — pronoun-indexed register
    ("vouvoyer", "fr", "formal address"),
    ("tutoyer",  "fr", "informal address"),
    # Thai — register particles
    ("ครับ",     "th", "polite particle male"),
    ("ค่ะ",      "th", "polite particle female"),
    ("นะ",       "th", "softening particle"),
    # Indonesian — register markers
    ("Anda",     "id", "formal you"),
    ("kamu",     "id", "informal you"),
    ("bapak",    "id", "respectful address male"),
]

SENTENCES = {
    ("敬語", "ja"): [
        "日本のビジネス文化では敬語の使い方が非常に重要です。",
        "彼女は敬語を丁寧に使って、上司に報告した。",
        "敬語を学ぶことは、日本語習得の大きな課題のひとつです。",
    ],
    ("タメ口", "ja"): [
        "初対面なのにタメ口で話しかけてきたので驚いた。",
        "親友とはいつもタメ口で話している。",
        "上司にタメ口を使うのは非常に失礼な行為だ。",
    ],
    ("謙譲語", "ja"): [
        "「いただく」は謙譲語の代表的な例です。",
        "謙譲語は自分を低めることで相手への敬意を示します。",
        "ビジネスの場では謙譲語を正しく使うことが求められます。",
    ],
    ("丁寧語", "ja"): [
        "丁寧語は相手への基本的な礼儀を示す言葉遣いです。",
        "「です・ます」体は丁寧語の基本形です。",
        "店員はお客様に丁寧語で話しかけます。",
    ],
    ("존댓말", "ko"): [
        "처음 만나는 사람에게는 존댓말을 사용하는 것이 예의입니다.",
        "그는 어른들 앞에서 항상 존댓말을 썼다.",
        "한국어에서 존댓말은 사회적 관계를 반영합니다.",
    ],
    ("반말", "ko"): [
        "친한 친구 사이에서는 보통 반말을 사용한다.",
        "모르는 사람에게 반말을 쓰면 실례가 될 수 있다.",
        "그들은 금방 친해져서 반말로 대화하기 시작했다.",
    ],
    ("경어", "ko"): [
        "한국 사회에서 경어는 나이와 직위에 따라 달라집니다.",
        "경어를 제대로 사용하는 것은 사회생활에서 매우 중요합니다.",
        "그는 선배에게 경어를 사용하여 존경심을 표현했다.",
    ],
    ("siezen", "de"): [
        "Im Berufsleben ist es üblich, neue Kollegen zu siezen.",
        "Sie können mich ruhig siezen, wir kennen uns kaum.",
        "Ob man jemanden siezt oder duzt, hängt von der Situation ab.",
    ],
    ("duzen", "de"): [
        "In vielen Start-ups ist es normal, alle Mitarbeiter zu duzen.",
        "Nach Jahren als Nachbarn schlugen sie vor, sich zu duzen.",
        "Das Duzen unter Fremden ist in manchen Kulturen ungewöhnlich.",
    ],
    ("vouvoyer", "fr"): [
        "Il est d'usage de vouvoyer son supérieur hiérarchique en France.",
        "Je préfère vouvoyer les inconnus par respect.",
        "Vouvoyer quelqu'un montre une certaine distance formelle.",
    ],
    ("tutoyer", "fr"): [
        "Entre amis, on se tutoie naturellement.",
        "Elle lui a proposé de se tutoyer après plusieurs réunions.",
        "Tutoyer son professeur peut sembler impoli dans certains contextes.",
    ],
    ("ครับ", "th"): [
        "ผมจะไปพรุ่งนี้ครับ",
        "ขอบคุณมากครับ สำหรับความช่วยเหลือ",
        "คุณต้องการอะไรเพิ่มเติมไหมครับ",
    ],
    ("ค่ะ", "th"): [
        "หนูเข้าใจแล้วค่ะ",
        "ขอโทษนะคะ ฉันมาสายนิดหน่อย",
        "ยินดีต้อนรับค่ะ",
    ],
    ("นะ", "th"): [
        "ไปด้วยกันนะ อย่าทิ้งกัน",
        "ระวังด้วยนะ ถนนลื่น",
        "กินข้าวก่อนนะ ค่อยออกไป",
    ],
    ("Anda", "id"): [
        "Apakah Anda sudah membaca laporan tersebut?",
        "Kami mengundang Anda untuk hadir dalam acara ini.",
        "Silakan Anda duduk di kursi yang tersedia.",
    ],
    ("kamu", "id"): [
        "Kamu mau ikut ke mana hari ini?",
        "Aku pikir kamu sudah tahu masalah ini.",
        "Kamu kelihatan lelah, istirahat dulu saja.",
    ],
    ("bapak", "id"): [
        "Selamat pagi, Bapak. Ada yang bisa saya bantu?",
        "Bapak direktur sedang ada rapat penting.",
        "Izin melapor, Bapak, tugas sudah selesai.",
    ],
}


def main():
    words_rows = []
    sents_rows = []

    for word, lang, anchor in WORDS:
        words_rows.append({
            "word": word,
            "lang": lang,
            "anchor": anchor,
            "category": "register",
        })
        key = (word, lang)
        for i, sent in enumerate(SENTENCES[key]):
            sents_rows.append({
                "word": word,
                "lang": lang,
                "sent_idx": i,
                "sentence": sent,
            })

    with open(WORDS_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["word", "lang", "anchor", "category"])
        writer.writeheader()
        writer.writerows(words_rows)

    with open(SENTS_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["word", "lang", "sent_idx", "sentence"])
        writer.writeheader()
        writer.writerows(sents_rows)

    print(f"Wrote {len(words_rows)} register words -> {WORDS_OUT}")
    print(f"Wrote {len(sents_rows)} sentences -> {SENTS_OUT}")
    langs = sorted({lang for _, lang, _ in WORDS})
    print(f"Languages: {langs}")


if __name__ == "__main__":
    main()
