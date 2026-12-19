"""Buyer corrections, refusal and comparison at the scale of a quoted price."""

import math
import re

from amounts import amount
from candidates import extract

REFUSAL = re.compile(
    r"^\s*[,!.]?\s*(?:я\s+)?(?:не готов[аы]?|не (?:куплю|возьму|потяну|дам|буду брать)|мне дорого|слишком дорого|для меня дорого)\b",
    re.I,
)
FIX = re.compile(
    r"^\s*[,!.]?\s*(?:я\s+)?(?:ошиб(?:ся|лась)|описка|опечатка|перепутал[а]?|имел[а]? в виду)\b",
    re.I,
)
UNIT = re.compile(r"(тыс|тыщ|млн|миллион|лям|[кт]\b|тр\b)", re.I)


def rejected(ms, c):
    i, a, b, _, _, s = c
    right = ms[i]["text"][b:]
    if REFUSAL.search(right) or FIX.search(right):
        return True
    if not right.strip(" \n.?!,") and i + 1 < len(ms) and not ms[i + 1]["side"]:
        nxt = ms[i + 1]["text"]
        return bool(FIX.search(nxt) and re.search(r"\d", nxt))
    return False


def comparison(ms, cs, values):
    seller = [
        amount(m["text"][a:b])
        for m in ms
        if m["side"]
        for a, b, *_ in extract(m["text"])
        if UNIT.search(m["text"][a:b])
    ]
    anchors = [
        n
        for n in seller + [n for n, c in zip(values, cs) if UNIT.search(c[-1])]
        if n >= 1000
    ]

    def align(n):
        if not anchors or not 0 < n < 1000:
            return n
        scaled = min(
            (n, n * 1000, n * 1000000),
            key=lambda x: min(abs(math.log(x / a)) for a in anchors),
        )
        return scaled if any(0.4 <= scaled / a <= 2 for a in anchors) else n

    aligned = [align(n) for n in values]
    neg = [rejected(ms, c) for c in cs]
    peak = max((n for n, bad in zip(aligned, neg) if not bad), default=0)
    for j, c in enumerate(cs):
        i, a, b, _, _, s = c
        left = ms[i]["text"][:a].lower()
        right = ms[i]["text"][b:].lower()
        prev = next(
            (aligned[k] for k in range(j - 1, -1, -1) if cs[k][0] < i and not neg[k]), 0
        )
        n = aligned[j]
        yield [
            neg[j],
            bool(
                re.search(
                    r"не готов|не буду|ошиб|имел.?.в виду|опечатк|хотел", left[-32:]
                )
            ),
            bool(
                re.match(
                    r"\s*(?:это за как|это за что|стоит|дорого|но могу|не подходит)",
                    right,
                )
            ),
            bool(re.search(r"модел|марка|пробег|размер|год выпуска", left[-30:])),
            math.log1p(n),
            n == peak,
            n / max(1, peak),
            math.log((n + 1) / (prev + 1)) if prev else 0,
            min((abs(math.log((n + 1) / (x + 1))) for x in seller), default=-1),
        ]


def none_rows(X, starts):
    import numpy as np

    # Preserve the shared context, pool candidate indicators for the NONE alternative.
    empty = np.maximum.reduceat(X, starts, axis=0)
    empty[:, :40] = X[starts, :40]
    return empty
