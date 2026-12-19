"""Generate alternative boundaries. Always slice the unmodified buyer message."""

import re

from data import MASK

CORE = re.compile(
    r"(?<!\d)(?:\d{1,3}(?:[ \u00a0\u202f.,’']\d{3})+(?!\d)(?:[.,]\d+)?|\d+(?:[.,]\d+)?)"
)
SCALE = r"(?:тысяч(?:ами|у|а|и)?|тыщ[иауы]?|тыс|миллион(?:а|ов)?|милион(?:а|ов)?|мильон(?:а|ов)?|млн|мил|мл|лям(?:а|ов)?|кк|тысяч[уе]|тысч|тисяч|тысячь|тыш|тыр|тыщщ?|тсч|тис|тиш|ть|лур|лимон(?:а|ов)?|[мткkm])"
MONEY = r"(?:руб(?:лей|ля|ль|ли)?|рубл[яь]|р|рэ|доллар(?:ов|а)?|дирхам|рубле|₽|\$|€)"
END = r"(?![а-яёa-z])"
SUFFIX = re.compile(
    r"[ \t\xa0]*(?:"
    + SCALE
    + r"(?:\.?[ \t\xa0]*"
    + MONEY
    + r")?|"
    + MONEY
    + r"|-?ку|тр|штук)"
    + END
    + r"\.?",
    re.I,
)
MULTI = re.compile(
    r"[ \t\xa0]*(?:млн|миллион(?:а|ов)?|лям|м|мил|тыс|т)\.?\s*\d+(?:[.,]\d+)?", re.I
)
WORD = re.compile(
    r"\b(?:один|одна|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|сотк[ауи]|сотен|тыс|тысяч[аиу]?|тыщ[ауи]?|полтор[аы]|пол(?:\s?цены|миллиона|тысячи)|миллион(?:а|ов)?|мильон|милион|лям(?:он|а|ов)?|полтинник|десятку|косарь|пят[её]рку|лимон|единичку|тр[ёе]хсот|двестиписят|пятьсят)\b",
    re.I,
)


PERIOD = re.compile(
    r"(?:[ \t]*(?:/|в |за )\s*(?:мес(?:яц)?|час|сутки|день|квадрат|куб|человека)|\s*\+\s*(?:ку|коммуналк[аиу]|сч[её]тчики))\b",
    re.I,
)
EXTRA = re.compile(
    r"(?:[ \t]*[₽$€]|[.,]\s*(?:тыс(?:яч)?|тр|руб|млн|р|мл|т|к)(?![а-яa-z])\.?|[ \t]+нал\b|"
    + PERIOD.pattern
    + r")",
    re.I,
)
BROKEN = re.compile(
    r"(?<!\d)\d{1,3}(?:(?:\s*[.:,]\s+|\s+[.,:]\s*|:)\d{3})+(?!\d)|(?<!\d)\d{1,2}(?:['’]|\s+,\s*|,\s+)\d{1,2}(?!\d)"
)
PREFIX = re.compile(
    r"\b(?:тысяч[аиу]?|тыщ[аиу]?|лям|миллион|мил|млн)\s+(?:за\s+)?\d+(?:[.,]\d+)?", re.I
)


def clean(t):
    return MASK.sub(lambda m: " " * len(m[0]), t)


def extract(t, suffix=SUFFIX):
    s = clean(t)
    spans = {}

    def add(a, b, base, level):
        if (a, b) not in spans or level < spans[a, b][1]:
            spans[a, b] = base, level

    def expand(a, b, level):
        u = suffix.match(s, b)
        if u:
            add(a, u.end(), b, level)
            if u[0].endswith("."):
                add(a, u.end() - 1, b, level)
        u = MULTI.match(s, b)
        if u:
            add(a, u.end(), b, level)
            u2 = suffix.match(s, u.end())
            if u2:
                add(a, u2.end(), b, level)

    for m in CORE.finditer(s):
        a, b = m.span()
        add(a, b, b, 0)
        expand(a, b, 1)
        # Currency signs can touch the next word. An ordinary letter cannot.
        extra = EXTRA.match(s, b)
        if extra:
            add(a, extra.end(), b, 1)
        if u := suffix.match(s, b):
            period = PERIOD.match(s, u.end())
            if period:
                add(a, period.end(), b, 1)
        if not m[0].isdigit():
            for n in re.finditer(r"\d+", m[0]):
                i, j = a + n.start(), a + n.end()
                add(i, j, j, 1)
                expand(i, j, 1)
    for m in BROKEN.finditer(s):
        a, b = m.span()
        add(a, b, b, 1)
        expand(a, b, 1)
    for m in PREFIX.finditer(s):
        a, b = m.span()
        add(a, b, b, 2)
        expand(a, b, 2)
    words = list(WORD.finditer(s))
    for k, m in enumerate(words):
        b = m.end()
        for w in words[k : k + 5]:
            if w.start() != m.start() and not s[b : w.start()].isspace():
                break
            b = w.end()
            add(m.start(), b, b, 2)
            expand(m.start(), b, 2)
    return [(a, b, base, level) for (a, b), (base, level) in sorted(spans.items())]


def generate(ms, extractor=extract):
    return [
        (i, a, b, base, level, m["text"][a:b])
        for i, m in enumerate(ms)
        if not m["side"]
        for a, b, base, level in extractor(m["text"])
    ]


# Additional spellings used only by the multiple-choice model.
Q_SUFFIX = re.compile(SUFFIX.pattern.replace("|лур|", "|"), re.I)

EXTRA_SPAN = re.compile(
    r"(?<!\d)(?:\d{4,5}(?:[ \xa0]\d{3})+|\d+(?:[.,]\d+)?[-–—]\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s*\+\s*\d{4,}|\d+[.]?\s*(?:миль|[мл])[\s.]*\d{2,3}|\d+(?:\.\d{3})+\.|\d+[ ]?[оО]{1,3}|\d{1,3}\s+\d{2}(?!\d)|\d+[.]\s+\d{1,2}|\d+/\d{3})(?!\d)",
    re.I,
)
ABBR = re.compile(
    r"\s*(?:тыч|тч|тисич|ты|ток|тым|м\s*\.?\s*л\s*\.?\s*н\.?|л|сот|десятк[аи]|тр/м2|с\s*ку|ежемесячн\w*|с ндс|за 1 кв\.? м|нал|р\.кг|максимум|потолок)(?![а-яё])",
    re.I,
)


def extended(t):
    s = clean(t)
    spans = {(a, b): (base, level) for a, b, base, level in extract(t, Q_SUFFIX)}
    for m in EXTRA_SPAN.finditer(s):
        a, b = m.span()
        spans.setdefault((a, b), (b, 2))
        if u := Q_SUFFIX.match(s, b):
            spans.setdefault((a, u.end()), (b, 2))
    for (a, b), (base, level) in list(spans.items()):
        if u := ABBR.match(s, b):
            spans.setdefault((a, u.end()), (base, 2))
        if s[b : b + 1] == "." and "." in s[a:b]:
            spans.setdefault((a, b + 1), (base, 2))
    return [
        (a, b, base, level)
        for (a, b), (base, level) in sorted(spans.items())
        if t[a:b] == t[a:b].strip() and not MASK.search(t[a:b])
    ]
