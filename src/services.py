"""Conservative contextual corrections for the Services category."""

import re

from role_filter import reason


def refine(messages, candidates, prediction):
    offers = []
    rejected = []
    for j, a, b, _, _, value in candidates:
        msg = messages[j]
        if msg["side"]:
            continue
        left = msg["text"][:a].lower()[-90:]
        right = msg["text"][b:].lower()[:85]
        if value == prediction:
            exclude = reason(left, right, value, "", "Services") in {
                "refusal",
                "other",
                "fee",
                "history",
            }
            exclude |= bool(
                re.search(
                    r"(?:кредит\s*[+ –-]*|доплатой\s*(?:максимум\s*)?|предложили за |приедут смотреть за |реализовать (?:в районе |за )[\d–-]*)$",
                    left,
                )
            )
            exclude |= bool(
                re.search(
                    r"^.{0,32}(?:повеселили|не входят в ремонт|вроде как\?)", right
                )
            )
            exclude |= bool(
                re.fullmatch(r"\d+(?:,\d+){2,}", value) and "бюджетно" in left
            )
            if re.search(r"\b(?:отдам|заберу|куплю) за\s*$", left):
                exclude = False
            rejected.append(exclude)
        if re.search(
            r"(?:я бы хотел за|по цене планирую|куплю(?: за)?|мой бюджет)\s*$", left
        ) or re.match(r"^[.,!\s]*(?:мой )?бюджет\b", right):
            if not re.match(
                r"^\d|^\s*(?:шт|кг|км|час|метр|год|дн|руб|тыс|[ктр]\b|₽)", right
            ) and not re.search(r"\d$", left):
                offers.append((j, a, value))
    if prediction != "NONE" and not (rejected and all(rejected)):
        return prediction
    if len({(j, a) for j, a, _ in offers}) == 1:
        return max((s.rstrip(".") for _, _, s in offers), key=len)
    return "NONE"
