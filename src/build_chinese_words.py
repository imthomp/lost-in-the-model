"""
Build data/chinese_words.csv and data/chinese_sentences.csv.

Word list follows litm-3 predictions:
  High-density (predicted most flattened):  面子, 关系, 孝, 仁, 家, 功夫, 道, 朋友
  Low-density  (predicted least flattened): 将就, 折腾, 缘分, 天人合一
  Controls (translatable Chinese words, length/frequency-matched): see below

Format mirrors data/words.csv and data/sentences.csv so the existing
extract_embeddings.py pipeline can consume them with --words-file.

Run:
    python src/build_chinese_words.py

Outputs:
  data/chinese_words.csv     — word, lang, anchor, category, litm3_prediction
  data/chinese_sentences.csv — word, lang, sent_idx, sentence
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORDS_OUT = ROOT / "data" / "chinese_words.csv"
SENTS_OUT = ROOT / "data" / "chinese_sentences.csv"

# (word, english_anchor, category, litm3_prediction)
# litm3_prediction: "high" = predicted most flattened, "low" = predicted least
WORDS = [
    # ── High-density: predicted most flattened ──────────────────────────────
    ("面子", "face",           "untranslatable", "high"),
    ("关系", "connections",    "untranslatable", "high"),
    ("孝",   "filial piety",  "untranslatable", "high"),
    ("仁",   "benevolence",   "untranslatable", "high"),
    ("家",   "family",        "untranslatable", "high"),
    ("功夫", "kung fu",       "untranslatable", "high"),
    ("道",   "the way",      "untranslatable", "high"),
    ("朋友", "friend",        "untranslatable", "high"),
    # ── Low-density: predicted least flattened ──────────────────────────────
    ("将就", "make do",       "untranslatable", "low"),
    ("折腾", "turmoil",       "untranslatable", "low"),
    ("缘分", "fate",          "untranslatable", "low"),
    ("天人合一", "unity",    "untranslatable", "low"),
    # ── Controls: translatable Chinese words ────────────────────────────────
    ("椅子", "chair",         "control",        "na"),
    ("书",   "book",          "control",        "na"),
    ("树",   "tree",          "control",        "na"),
    ("水",   "water",         "control",        "na"),
    ("门",   "door",          "control",        "na"),
    ("手",   "hand",          "control",        "na"),
    ("路",   "road",          "control",        "na"),
    ("眼睛", "eye",           "control",        "na"),
]

# 3 native-language sentences per word
SENTENCES = {
    "面子": [
        "他在朋友面前丢了面子，感到非常尴尬。",
        "给别人留面子是中国文化中重要的社交礼仪。",
        "这件事关系到他的面子，所以他格外谨慎。",
    ],
    "关系": [
        "在中国，建立良好的关系对做生意非常重要。",
        "他们之间的关系超越了普通的商业伙伴关系。",
        "靠关系办事在某些场合仍然十分普遍。",
    ],
    "孝": [
        "孝是中国传统文化的核心价值之一。",
        "他以孝顺父母而闻名于乡里。",
        "《孝经》阐述了孝道的深刻含义。",
    ],
    "仁": [
        "孔子认为仁是做人的最高道德标准。",
        "仁者爱人，这是儒家思想的核心。",
        "他以仁义待人，深受邻里尊敬。",
    ],
    "家": [
        "在中国文化中，家不仅指居所，更代表家族的延续。",
        "他心中的家包含了祖先的记忆和后代的责任。",
        "离家在外，她常常思念那个充满温情的家。",
    ],
    "功夫": [
        "他练习功夫已有二十年，深知其中的艰辛。",
        "真正的功夫不只是武术，还包括做事的心态和耐力。",
        "这幅画展现了画家深厚的功夫，每一笔都精心雕琢。",
    ],
    "道": [
        "老子的《道德经》探讨了道的无为本质。",
        "道可道，非常道——道是难以言说的宇宙法则。",
        "他修行多年，渐渐领悟了处世之道。",
    ],
    "朋友": [
        "真正的朋友在困难时期不离不弃。",
        "在儒家思想中，朋友之义是五伦之一。",
        "他们之间的朋友情谊经历了时间的考验。",
    ],
    "将就": [
        "条件有限，我们只能将就着用这些工具。",
        "她不是一个会随便将就的人，做事总是力求完美。",
        "出门在外，很多事情都要将就一下。",
    ],
    "折腾": [
        "这件事折腾了他好几年，最终还是没有结果。",
        "别再折腾了，就按原来的计划做吧。",
        "来回折腾让大家都精疲力竭。",
    ],
    "缘分": [
        "他们相识于异乡，感叹这段不寻常的缘分。",
        "中国人相信人与人之间的相遇都是缘分的安排。",
        "能在茫茫人海中相遇，真是一种难得的缘分。",
    ],
    "天人合一": [
        "天人合一是中国哲学中人与自然和谐共处的理想境界。",
        "道家追求天人合一，强调顺应自然的生活方式。",
        "中国园林的设计体现了天人合一的美学理念。",
    ],
    # Controls
    "椅子": [
        "请把椅子搬到桌子旁边。",
        "这把椅子的木头非常坚硬耐用。",
        "他坐在椅子上看书，直到夜深。",
    ],
    "书": [
        "他从图书馆借了一本关于历史的书。",
        "书是人类知识的宝库。",
        "她把书放在桌上，准备明天复习。",
    ],
    "树": [
        "院子里有一棵百年老树。",
        "孩子们在树下玩耍。",
        "秋天到了，树上的叶子变成了金黄色。",
    ],
    "水": [
        "他喝了一杯水，感觉好多了。",
        "水是生命之源。",
        "山间的溪水清澈见底。",
    ],
    "门": [
        "请把门关上，外面风很大。",
        "他推开门，走进了会议室。",
        "这扇木门已经有一百年的历史了。",
    ],
    "手": [
        "她用手捂住了嘴，忍住笑声。",
        "他的手因为长期劳动而变得粗糙。",
        "孩子紧紧握住母亲的手，不肯放开。",
    ],
    "路": [
        "这条路通往山顶的寺庙。",
        "雨后的路变得泥泞不堪。",
        "他站在岔路口，不知该走哪条路。",
    ],
    "眼睛": [
        "她有一双明亮的眼睛。",
        "长时间盯着屏幕让他的眼睛很疲劳。",
        "眼睛是心灵的窗户。",
    ],
}


def main():
    words_rows = []
    sents_rows = []

    for word, anchor, category, prediction in WORDS:
        words_rows.append({
            "word": word,
            "lang": "zh",
            "anchor": anchor,
            "category": category,
            "litm3_prediction": prediction,
        })
        for i, sent in enumerate(SENTENCES[word]):
            sents_rows.append({
                "word": word,
                "lang": "zh",
                "sent_idx": i,
                "sentence": sent,
            })

    with open(WORDS_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["word", "lang", "anchor", "category", "litm3_prediction"])
        writer.writeheader()
        writer.writerows(words_rows)

    with open(SENTS_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["word", "lang", "sent_idx", "sentence"])
        writer.writeheader()
        writer.writerows(sents_rows)

    print(f"Wrote {len(words_rows)} words -> {WORDS_OUT}")
    print(f"Wrote {len(sents_rows)} sentences -> {SENTS_OUT}")
    high = sum(1 for _, _, c, p in WORDS if c == "untranslatable" and p == "high")
    low  = sum(1 for _, _, c, p in WORDS if c == "untranslatable" and p == "low")
    ctrl = sum(1 for _, _, c, _ in WORDS if c == "control")
    print(f"  high-density untranslatables: {high}")
    print(f"  low-density untranslatables:  {low}")
    print(f"  controls:                     {ctrl}")


if __name__ == "__main__":
    main()
