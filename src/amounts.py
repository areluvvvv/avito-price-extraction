"""Monetary values are features only: never render one into a prediction."""

import math
import re
from functools import lru_cache

WORDS = {}
for values, words in [
    (
        range(1, 20),
        "один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать",
    ),
    (
        range(20, 100, 10),
        "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто",
    ),
    (
        range(100, 1000, 100),
        "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот",
    ),
]:
    WORDS.update(zip(words.split(), values))
WORDS.update(
    {
        "одна": 1,
        "одну": 1,
        "две": 2,
        "полтора": 1.5,
        "полторы": 1.5,
        "пару": 2,
        "полмиллиона": 500000,
        "полтысячи": 500,
        "полтинник": 50,
        "сотку": 100,
        "сотка": 100,
        "сотни": 100,
        "косарь": 1000,
        "трехсот": 300,
        "пятерку": 5,
        "десятку": 10,
        "двестиписят": 250,
        "пятьсят": 50,
        "единичку": 1,
    }
)
THOU = re.compile(r"тыс[а-я]*|тыщ[а-я]*|тисяч[а-я]*|т|тр|тыр|тыш|тсч|тис|к|k|ку|штук")
MILL = re.compile(r"мил[а-я]*|млн|мл|лям[а-я]*|лимон[а-я]*|кк|м|m")
TOKEN = re.compile(r"\d+(?:[ \xa0\u202f.,:’']\d+)*|[а-яa-z]+")
MONEY = re.compile(r"(?:руб[а-я]*|р|рэ|доллар[а-я]*|евро)(?![а-я])|[₽€$]")


def decimal(token):
    token = re.sub(r"\s+", "", token)
    parts = re.split(r"[.,:’']", token)
    if len(parts) == 1 or (len(parts[-1]) == 3 and parts[0] != "0"):
        return float("".join(parts))
    return float("".join(parts[:-1]) + "." + parts[-1])


@lru_cache(maxsize=60000)
def amount(raw):
    s = raw.lower().replace("ё", "е")
    s = re.sub(r"(?<=\d)\s*([.,:])\s*(?=\d)", r"\1", s)
    parts = TOKEN.findall(s)
    total = part = scale = 0.0
    prefix = 0.0
    for i, w in enumerate(parts):
        if w[0].isdigit():
            part += decimal(w)
        elif w in WORDS:
            part += WORDS[w]
        elif w in ("сотен", "сотни"):
            part = (part or 1) * 100
        elif THOU.fullmatch(w) or MILL.fullmatch(w):
            mult = 1000000.0 if MILL.fullmatch(w) else 1000.0
            if i == 0 and len(parts) > 1 and parts[1][0].isdigit() and mult == 1000:
                prefix = mult
                continue
            total += (part or 1) * mult
            part = 0.0
            scale = mult
    if prefix:
        part *= prefix
    if scale == 1000000 and 0 < part < 1000:
        part *= 1000
    return total + part


UNIT = re.compile(r"ты[сщш]|млн|мил|лям|лимон|[ткkmм](?![а-яa-z])|тр\b|руб|[₽€$]|р\b")
RIGHT = re.compile(
    r"\s*[-–—]\s*(\d+(?:[.,]\d+)?)\s*(тыс[а-я]*|тыщ[а-я]*|тр|т|к|k|млн|миллион[а-я]*|м)(?![а-яa-z])",
    re.I,
)


def comparable(raw, right):
    value = amount(raw)
    if not UNIT.search(raw.lower()) and (other := RIGHT.match(right)):
        value *= amount("1" + other[2])
    return value


def numeric_features(cs, ms):
    values = [comparable(x[-1], ms[x[0]]["text"][x[2] : x[2] + 30]) for x in cs]
    peak = max(values, default=0)
    for i, (msg, a, b, _, level, raw) in enumerate(cs):
        local = ms[msg]["text"]
        left = local[max(0, a - 35) : a].lower()
        right = local[b : b + 35].lower()
        n = values[i]
        lower = bool(re.match(r"\s*[-–—]\s*\d", right))
        upper = bool(re.search(r"\d\s*[-–—]\s*$", left))
        s = raw.lower()
        pre = re.search(
            r"(?:\bза|\bдо|\bдам|предлагаю|предложить|максимум|бюджет|уложиться|хотелось бы)\s*[:~+-]?\s*$",
            left,
        )
        after = re.match(
            r"\s*(?:заб|беру|возьму|отда|куп|уступ|смож|предл|готов|[?])", right
        )
        bad = re.search(
            r"(?:скидк[аиу]|скин(?:уть|ете|ь)|уступить на|доплат[айоуеы]*|доставк[ауи]|доставкой|пересылк[ауи]|доплачу|доплатить|сбросите)\s*(?:в|на|за|от|до|в размере)?\s*$",
            left,
        )
        bad_right = re.match(
            r"\s*(?:руб[а-я]*|р\.?|₽|тыс[а-я]*)?\s*(?:за доставк|доставк|доплат|скидк|скин|сброс)",
            right,
        )
        dim = re.match(
            r"\s*(?:кг|мм|см|км|час|лет|год|шт|м²|кв|мин|%|чел|соток|эт[ао]ж|[xх×*]\s*\d)",
            right,
        )
        size = re.search(r"\d\s*[xх×*]\s*$", left)
        digits = re.sub(r"\D", "", s)
        same = [k for k, x in enumerate(cs) if x[0] == msg and x[1] == a]
        contained = any(x[0] == msg and x[1] < a and x[2] >= b for x in cs)
        yield [
            math.log1p(n) / 15,
            n / max(1, peak),
            n == peak,
            bool(UNIT.search(s)),
            bool(MONEY.search(s)),
            n >= 1000,
            n >= 100000,
            n >= 1000000,
            n <= 31,
            1900 <= n <= 2035,
            lower,
            upper,
            bool(pre),
            bool(after),
            bool(bad),
            bool(bad_right),
            bool(dim),
            bool(size),
            len(digits) / 8,
            len(raw) / 16,
            raw.isdigit(),
            not digits,
            level == 2,
            "." in raw,
            "," in raw,
            " " in raw,
            s.endswith("."),
            n % 100 == 0,
            bool(re.match(r"\s*\.", right)),
            bool(re.match(r"\s*[?]", right)),
            bool(re.match(r"^\s*$", right)),
            bool(re.search(r"^\s*$", left)),
            bool(re.match(r"\s*(?:тыс|тыщ|млн|лям|руб|₽|[ткр]\b)", right)),
            b == max(cs[k][2] for k in same),
            contained,
            msg / max(1, len(ms) - 1),
            i / max(1, len(cs) - 1),
            math.log1p(len(cs)) / 4,
            bool(re.search(r"бюджет на услугу до:\s*-?\s*$", left)),
            bool(re.search(r"бюджет на услугу от:\s*-?\s*$", left)),
            bool(
                re.search(
                    r"(?:наш[её]л|предложили|видел|покупал|платил|стоит|продают)\w*\s*(?:за)?\s*$",
                    left,
                )
            ),
            bool(
                re.search(
                    r"(?:наш[её]л|предложили|видел|покупал|платил|стоит|продают)", right
                )
            ),
        ]
