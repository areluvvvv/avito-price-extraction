"""Resolve short replies, quoted fees and repeated sums in Services."""

import re

from candidates import CORE, SUFFIX, clean

# Informal spellings can fall outside the fixed candidate pool used by the models.
PRICE = re.compile(
    rf"(?P<price>{CORE.pattern}(?:[ \t]*(?:т/р|к[ау])\b|{SUFFIX.pattern})?)", re.I
)
ASK_PRICE = re.compile(
    r"^(?:здравствуйте[.,!]?\s*)?(?:какая\s+|а\s+)?(?:у вас\s+)?"
    r"(?:(?:ваша|крайняя|последняя|минимальная|желаемая)\s+)*цен[ау][?!. ]*$",
    re.I,
)
PROPOSAL = re.compile(
    r"(?:\b(?:вижу|оцениваю) цену\s*(?:в )?|"
    r"\b(?:сейчас|теперь) (?:по низу рынка |готов отдать за )|"
    r"\bмогу (?:дать|предложить)\s*[:–-]?\s*)$",
    re.I,
)
ACCEPTABLE = re.compile(
    r"^\s*[,–-]?\s*(?:это\s+)?(?:норма|нормально|приемлемо|меня устроит)\b", re.I
)


def excluded(buyers, price):
    """Check all uses of the selected number before excluding it."""
    token = rf"(?<!\d){re.escape(price)}(?!\d)"
    uses = [s for s in buyers if re.search(token, s, re.I)]
    if not uses:
        return False
    if any(
        re.search(r"\b(?:куплю|заберу|готов\w* заплатить|предлагаю)\b", s, re.I)
        for s in uses
    ):
        return False
    if all(
        re.search(
            r"(?:ранее|в прошл\w+|был[аи]? (?:запуск|проект|заказ)|пробовали).{0,180}\bбюджет\s*"
            + token,
            s,
            re.I | re.S,
        )
        for s in uses
    ):
        return True
    if any(
        re.search(
            token + r"\s*(?:р\.?|руб\.?|₽)?\s*(?:за )?(?:доставка|доставку|курьер)\b",
            s,
            re.I,
        )
        for s in uses
    ):
        return (
            any(re.search(r"\b(?:курьер\w*|самовывоз\w*)\b", s, re.I) for s in buyers)
            and len(uses) > 1
        )
    for i, text in enumerate(buyers):
        if re.search(
            r"наш(?:[её]л|л[аи]) (?:уже )?(?:более )?(?:выгодн\w+ предложени\w+|дешевле)",
            text,
            re.I,
        ):
            if all(
                s in buyers[i + 1 : i + 3]
                and re.fullmatch(r"(?:за )?" + token + r"[.! ]*", s, re.I)
                for s in uses
            ):
                return True
    return False


def resolve(messages, prediction):
    turns = [(m["side"], clean(m["text"]).strip()) for m in messages]
    originals = [m["text"] for m in messages if not m["side"]]
    turns = [(side, s) for side, s in turns if s]
    buyers = [s for side, s in turns if not side]
    seller = ""
    gap = 0
    offers = set()
    for i, (side, text) in enumerate(turns):
        if side:
            seller, gap = text, 0
            continue
        gap += 1
        after = turns[i + 1 : i + 3]
        for m in PRICE.finditer(text):
            raw = m["price"].rstrip(".")
            # Masked identifiers must never become whitespace inside an amount.
            if not any(raw in s for s in originals):
                continue
            left, right = text[: m.start()], text[m.end() :]
            alone = not left and not right.strip(" !.")
            if prediction != "NONE":
                # Prefer the explicit scale when a later bid abbreviates the same amount.
                if (
                    prediction.isdigit()
                    and re.fullmatch(prediction + r"(?:[кk]|000)", raw, re.I)
                    and re.search(
                        r"\b(?:примете|отдам|прода[её]м|куплю|заберу)\b.{0,100}\bза\s*$",
                        left,
                        re.I,
                    )
                    and any(
                        re.search(r"\bза\s+" + prediction + r"\b", s, re.I)
                        for side, s in turns[i + 1 :]
                        if not side
                    )
                ):
                    return raw
                if (
                    re.search(r"\bза\s*$", left, re.I)
                    and ACCEPTABLE.match(right)
                    and any(
                        side and re.search(rf"(?<!\d){re.escape(prediction)}(?!\d)", s)
                        for side, s in turns[:i]
                    )
                ):
                    return raw
                continue
            if re.match(r"\s*(?:км|шт|лет|год|метр|м²|кг|час|дн|мин)\b", right, re.I):
                continue
            if alone and gap <= 2 and ASK_PRICE.fullmatch(seller):
                offers.add(raw)
            if (
                alone
                and gap == 1
                and re.search(r"\d.*(?:тыс|руб|₽|тр\b)", seller, re.I)
                and after
            ):
                if not after[0][0] and re.fullmatch(
                    r"готов[аы]?[!. ]*", after[0][1], re.I
                ):
                    offers.add(raw)
            if (
                PROPOSAL.search(left)
                and not re.search(r"\bне\s+(?:могу|вижу)\b", left, re.I)
                and not re.search(r"\b(?:на сайте|в объявлении|у вас)\b", text, re.I)
            ):
                offers.add(raw)
            if re.search(r"\bза\s*$", left, re.I) and re.match(
                r"\s*(?:(?:сегодня|завтра) )?(?:(?:сможем|можно) )?договори(?:ться|мся)\b",
                right,
                re.I,
            ):
                offers.add(raw)
            if (
                raw.endswith("₽")
                and not right.strip(" ?!.")
                and re.search(r"\bинтересует\b", left, re.I)
                and after
                and after[0][0]
                and re.search(
                    r"за (?:эту|такую|данную) цену (?:нет|не )", after[0][1], re.I
                )
            ):
                offers.add(raw)
    if prediction != "NONE":
        return "NONE" if excluded(buyers, prediction) else prediction
    return offers.pop() if len(offers) == 1 else "NONE"
