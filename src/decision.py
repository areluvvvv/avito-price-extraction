"""Combine repeated occurrences by exact text and reason about explicit offers."""

import re

from amounts import comparable
from signals import rejected

# These narrow patterns mean that the sum itself is an extra charge.
# "С доставкой за 5000 заберу" and "скинете до 5000" are full offers.
EXTRA_LEFT = re.compile(
    r"(?:\b(?:скидк[ауи]|скидочк[ауи]|доплат[ауые]|доплатой|доплачу|доплатить|сбросить на|скинуть на|скинете на|уступите на)\s*(?:в размере|будет|с моей стороны|в|на|до|:|=)?"
    r"|\b(?:стоимость доставки|цена доставки|за доставку|доставка|пересылка|за пересылку)\s*(?:будет|стоит|за|в|обойдется|:|=)?)\s*$",
    re.I,
)
EXTRA_RIGHT = re.compile(
    r"^\s*(?:за доставку|за пересылку|доплат[ауы]|доплачу|скидк[ауи])(?:\b|$)", re.I
)
LEFT_OFFER = re.compile(
    r"(?:бюджет(?: на услугу)?(?: до)?|максимум|потолок|предлагаю|предложить|дам|даю|могу дать|готов дать|заберу за|куплю за|возьму за|отдадите за|уступите за)\s*[:≈~+-]?\s*$",
    re.I,
)
RIGHT_OFFER = re.compile(
    r"^\s*(?:я |сегодня |завтра |сейчас |могу |готов[аы]? |сразу )*(?:отдади|заб[еи]|куплю|беру|возьму|предлагаю|предложу|готов[аы]?\b|уступите|дам\b|максимум\b|бюджет\b)",
    re.I,
)
OTHER = re.compile(
    r"(?:наш[её]л|видел|купил|взял|брал|продал|покупал|предлагали|предложили|раньше|у других|на озоне|за доставку|скидку|доплату)\w*\s*(?:за|по)?\s*$",
    re.I,
)
REPORTED_LEFT = re.compile(
    r"(?:наш[её]л|нашла|нашли|взял[аи]?|покупал[аи]?|купил[аи]?|видел[аи]?|у других|на озоне)\s*(?:уже\s*)?(?:за|по)\s*$",
    re.I,
)
REPORTED_RIGHT = re.compile(
    r"^\s*(?:(?:я|уже|вчера|сегодня|ещ[её])\s+)*(?:наш[её]л|нашла|нашли|купил[аи]?|брал[аи]?|покупал[аи]?|видел[аи]?|у других|на озоне)\b",
    re.I,
)
BUDGET = re.compile(
    r"(?:бюджет(?: на (?:покупку|услугу|работу))?|по бюджету|готов заплатить|могу предложить|могу дать|готов дать)\s*[:≈~+-]?\s*$",
    re.I,
)
RANGE = re.compile(r"^\s*[-–—]\s*(?=\d)")
INVALID = re.compile(r"\\u[0-9a-fA-F]{4}|<[^>]+>|[\x00-\x1f]")


def eligible(raw):
    return (
        bool(raw)
        and raw.strip() == raw
        and not raw.endswith("?")
        and not INVALID.search(raw)
    )


def withdrawn(ms, c):
    """Do not confuse a buyer's ceiling or question with an actual refusal."""
    i, a, b, _, _, _ = c
    left = ms[i]["text"][:a]
    right = ms[i]["text"][b:]
    if re.search(r"(?:больше|выше|ниже|меньше|дороже|свыше)\s*$", left, re.I):
        return False
    if re.match(r"\s*не готовы\b", right, re.I) and (
        "?" in right or re.search(r"\bвы\b", left, re.I)
    ):
        return False
    if re.search(r"\bхотел[аи]?\s*$", left, re.I) and re.match(
        r"\s*,?\s*но\s+(?:готов|могу|отдам|соглас)\w*.*\d", right, re.I
    ):
        return True
    nxt = next((m["text"] for m in ms[i + 1 : i + 5] if not m["side"]), "")
    if not re.search(r"\d", right) and re.match(
        r"^\s*(?:я\s+)?(?:ошибся|ошиблась|опечатка|перепутал[а]?)\b.*\d", nxt, re.I
    ):
        return True
    return rejected(ms, c)


def rules(ms, cs, v):
    """For each occurrence: legal output, plus pairs of comparable explicit offers."""
    legal = []
    explicit = []
    budgets = []
    for j, (i, a, b, _, _, raw) in enumerate(cs):
        m = ms[i]["text"]
        left_text = m[max(0, a - 65) : a]
        r = m[b : b + 65]
        invalid = not eligible(raw) or withdrawn(ms, cs[j])
        extra = EXTRA_LEFT.search(left_text) or EXTRA_RIGHT.search(r)
        # Delivery may be the service being purchased.
        if extra and v == "Services" and re.search(r"достав|пересыл", extra[0], re.I):
            extra = False
        quoted = REPORTED_LEFT.search(left_text) or REPORTED_RIGHT.search(r)
        invalid = invalid or bool(extra) or bool(quoted and not RIGHT_OFFER.search(r))
        legal.append(not invalid)
        if invalid or OTHER.search(left_text):
            continue
        if not (LEFT_OFFER.search(left_text) or RIGHT_OFFER.search(r)):
            continue
        if any(
            c[0] == i
            and c[1] <= a
            and c[2] >= b
            and (c[1] < a or c[2] > b)
            and c[-1].rstrip(".") != raw
            for c in cs
        ):
            continue
        value = comparable(raw, r)
        if value > 0:
            explicit.append((j, i, a, b, value))
    # Do not assume that 500 means 500,000, or that a time is a bid.
    changes = []
    for j, i, a, b, n in explicit:
        alternatives = [
            (m, k)
            for k, h, start, end, m in explicit
            if (h != i or start >= b or end <= a)
            and n < m <= 2 * n
            and bool(re.search(r"[а-яa-z]", cs[j][-1], re.I))
            != bool(re.search(r"[а-яa-z]", cs[k][-1], re.I))
        ]
        if alternatives:
            best = max(alternatives)[0]
            alternatives = [k for v1, k in alternatives if v1 == best]
            changes.append((j, alternatives))
    # Restrict range handling to a single number followed by a number, with
    # an explicit offer cue or currency unit. Carry the suffix for comparison.
    for j, (i, a, b, _, _, raw) in enumerate(cs):
        if not legal[j]:
            continue
        m = ms[i]["text"]
        gap = RANGE.match(m[b:])
        if not gap:
            continue
        k0 = b + gap.end()
        if not (
            LEFT_OFFER.search(m[max(0, a - 60) : a])
            or re.search(r"\bза\s*$", m[:a], re.I)
        ):
            continue
        low = comparable(raw, m[b:])
        rhs = [
            (k, comparable(c[-1], ""))
            for k, c in enumerate(cs)
            if c[0] == i and c[1] == k0 and legal[k]
        ]
        if not rhs or low <= 0:
            continue
        high = max(val for _, val in rhs)
        if BUDGET.search(m[max(0, a - 60) : a]) and re.search(
            r"\d\s*(?:[₽$€]|тыс|тыщ|млн|руб|т\.?р|[трк]\b)", m[k0 : k0 + 25], re.I
        ):
            winners = [k for k, val in rhs if val == high] if high > low else [j]
            budgets.append(winners)
        if high > low:
            changes.append((j, [k for k, val in rhs if val == high]))
        elif high < low:
            for k, val in rhs:
                if val == high:
                    changes.append((k, [j]))
    return legal, changes, budgets
