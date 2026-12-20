"""Recheck exact spans and strong bids without rewriting the ensemble's CSV."""

import re
from pathlib import Path

from amounts import UNIT, amount
from candidates import SUFFIX, clean
from data import rows
from offer_context import MEASURE, invalid, mentions, offer
from validate import read_predictions, write_checked

GROUPED = re.compile(
    rf"(?<!\d)\d{{1,3}}(?:[ \u00a0\u202f]{{2,}}\d{{3}})+(?!\d)(?:{SUFFIX.pattern})?",
    re.I,
)
EXTENSION = r"(?:/(?:мес(?:яц)?|м2|час)\b|₽|\s+(?:тыс\.руб|тисич)\b)"
UTILITIES = re.compile(r"\s+\+\s*(?:ку|сч[её]тчики|коммуналка)$", re.I)
REFERENCE = re.compile(
    r"\b(?:рынок|на авито такие за|цена был[ао]?|цена была ближе к|пока доеду|"
    r"в описании цена|в объявлении цена|сейчас платим|залог|комисси[яю]|"
    r"продавайте за|взнос|по какой цене стояла)\s*$"
)
NOT_BID = re.compile(
    r"^\s*(?:за (?:оба|обе|вс[её]) или|вы закупаете|это (?:за )?вс[её] или|"
    r"отдают\b|есть предложение|в наличии\s*\?|за что\?|продаю\b|говорят цена)"
)
BID = re.compile(
    r"^\s*[,!.-]?\s*(?:(?:это |мой )?(?:предел|потолок|максимум|максимально что|макс\b)|"
    r"(?:мы )?(?:сможем |можем )?с вами договорить|продажу рассмотрите|"
    r"(?:(?:есть|(?:сейчас )?у меня) )?на руках|не больше|не более|и по рукам|не отдадите|"
    r"готов[аы]? рассмотреть|налич(?:ными|кой|ка|ку дам)|налом|д1а йиг|барт хир|ял йиш)"
)
LIMIT = re.compile(
    r"\b(?:бюджет (?:до|около)|на руках (?:есть|только)|у меня только|финансы ровно|"
    r"(?:могу |смогу )?отдать сумму|предложить по цене|предл[ао]гаю (?:за|по)|"
    r"купить только за|купил[аи]? бы за|скидк[ау] до|лимит|не более|готов[аы]? на|"
    r"ищем (?:что-то )?до|есть наличка|за наличку за|дайте (?:на |в )?этот? раз (?:за|на)|"
    r"готов[аы]? отдать)\s*$"
)
UNRELATED = re.compile(
    r"\b(?:доплат\w*|обмен\w*|взнос|скидку на|пробег|в месяц|предоплат\w*|залог|"
    r"стоит|первоначальн\w*|высота|доставка|предлагают|продали|отдать могли|продадите|"
    r"автосалон даст|как будто|вес|куб|после продажи|цена ему|ей реально цена)\b"
)
BLOCK_BEFORE = re.compile(
    r"(?:\d[-:]|\d+\.\s+|\+\s*|\b(?:в|по времени|после|до конца|через|не за)\s+)$"
)
BLOCK_AFTER = re.compile(
    r"^\s*(?:[.,]\s*)?(?:[-–:]\s*\d|доплат|предлагали|на руках после|это не|это только|"
    r"согласован|к сожалению|я (?:\w+ )?прошу|у меня только|дорого)"
)


def boundary(texts, price):
    """Extract from the original string. Masked tokens are never group separators."""
    if price == "NONE":
        return price
    extension = re.compile(r"(?<!\d)" + re.escape(price) + EXTENSION, re.I)
    for text in texts:
        for match in GROUPED.finditer(text):
            if match[0].split()[0] == price and re.search(
                r"предлож|готов|забер|куплю|бюджет", text, re.I
            ):
                return match[0].rstrip(".")
        if (match := extension.search(text)) and sum(
            s.count(price) for s in texts
        ) == 1:
            return match[0]
    return price


def nonprice(item, history, category):
    """Filter comparisons, inquiries about an existing quote and trade-in extras."""
    left, right = item.left, item.right
    if REFERENCE.search(left) or NOT_BID.match(right):
        return True
    if re.match(r"\s*на (?:транспорт|доставк)", right) and re.search(
        r"уступите\s*$", left
    ):
        return True
    if re.search(r"\bцена\s*$", left) and "правильно понима" in history:
        return True
    if re.search(r"(?:скиньте|покажите) фото.*что за.*\bза\s*$", left):
        return True
    if "не предлагаю" in history and "анализ" in history:
        return True
    if category == "Realty" and re.match(
        r"\s*(?:я |мы )?(?:лучше )?в (?:гостинице|отеле|хостеле) (?:по)?жив", right
    ):
        return True
    if category == "Goods":
        if (
            "обмен" in history
            and "доплат" in history
            and re.search(r"давайте (?:хотя бы )?\s*$", left)
        ):
            return True
        if re.search(r"штанг|тягать железо", history) and re.search(
            r"(?:рост|вес|в пределах)\s*$", left
        ):
            return True
        if "нашли дешевле" in history and re.match(r"\s*согласован", right):
            return True
    return (
        category == "Transport" and left.strip() == "плюс" and right.strip() == "с меня"
    )


def relative(value, reference):
    """Compare shorthand such as '90 000' and '100' in the same conversation."""
    x, y = amount(value), amount(reference)
    if not x or not y:
        return 0
    if x / y > 100 and not UNIT.search(reference.lower()):
        y *= 1000
    elif x / y < 0.01 and not UNIT.search(value.lower()):
        x *= 1000
    return x / y


def eligible(item, history, category):
    left, right = item.left, item.right
    if MEASURE.match(right) or BLOCK_BEFORE.search(left) or BLOCK_AFTER.match(right):
        return False
    if UNRELATED.search(left[-32:]) or (
        re.search(r"\bна руках\b", right) and "дорога" in right
    ):
        return False
    if re.search(r"\b(?:обмен|доплат\w*)\b", history) and re.match(
        r"\s*не более", right
    ):
        return False
    if "оценка" in left[-24:] and "в этом диапазоне" not in right:
        return False
    return not invalid(item, category, history) and not nonprice(
        item, history, category
    )


def explicit(item, history, category):
    left, right = item.left, item.right
    if BID.match(right) or LIMIT.search(left):
        return True
    if re.search(r"\bза\s*$", left) and re.match(r"\s*если договоримся", right):
        return True
    if (
        re.search(r"\bу нас\s*$", left)
        and re.match(r"\s*есть\b", right)
        and "не готов" in history
    ):
        return True
    if (
        category == "Realty"
        and re.search(r"договориться на\s*$", left)
        and re.match(r"\s*(?:вместе )?с (?:ку\b|коммунал|жку)", right)
    ):
        return True
    if category == "Transport":
        if re.search(r"\bдо\s*$", left) and "в этом диапазоне" in right:
            return True
        if re.search(r"аренд\w* с выкупом", history) and re.search(
            r"\bна год\s+по\s*$", left
        ):
            return True
    if category == "Goods":
        if re.search(r"\bкакие есть варианты на\s*$", left):
            return True
        if (
            re.search(r"\bза\s*$", left)
            and re.match(r"\s*или\b", right)
            and "за наличку" in history
        ):
            return True
    return False


def higher_bid(item, history, category):
    left, right = item.left, item.right
    if re.match(r"\s*и по рукам", right) and not re.search(
        r"предлагаю|давай|ни вам", left
    ):
        return False
    if explicit(item, history, category):
        return True
    if re.fullmatch(r"(?:здравствуйте[.! ]*)?за\s*", left) and right.strip() == "?":
        return True
    return bool(
        re.search(r"\b(?:за|предложить|могу дать)\s*$", left)
        and offer(item, category, history, "")
    )


def refine(category, messages, price):
    texts = [m["text"] for m in messages if not m["side"]]
    if not any(re.search(r"\d", s) for s in texts):
        return price
    history = " ".join(clean(m["text"]).lower() for m in messages)
    if category == "Services":
        # Exclude unsolicited clearance lists, preserving explicit buyback quotes.
        sale = " ".join(texts).lower()
        if (
            "распродаю" in sale
            and re.search(r"\b(?:отдам|забер[её]те)\b", sale)
            and not re.search(r"\b(?:выкуп|скуп|куплю|бюджет)", history)
        ):
            return "NONE"
        return price
    if category == "Realty":
        price = UTILITIES.sub("", price)
    price = boundary(texts, price)
    items = [t for i, s in enumerate(texts) for t in mentions(s, i)]
    uses = [t for t in items if t.raw == price]
    if uses and all(nonprice(t, history, category) for t in uses):
        return "NONE"
    if price != "NONE" and not uses:
        return price

    options = [t for t in items if t.raw != price and eligible(t, history, category)]
    if price == "NONE":
        bids = [t.raw for t in options if explicit(t, history, category)]
        return max(bids, key=amount, default=price)
    # A large jump is often another item or a different unit. Keep the model's
    # choice unless the two offers are close enough to compare.
    bids = [
        (relative(t.raw, price), t.raw)
        for t in options
        if higher_bid(t, history, category)
    ]
    return max((pair for pair in bids if 1 < pair[0] <= 1.6), default=(1, price))[1]


def main():
    dest = Path("outputs/refined")
    dest.mkdir(parents=True, exist_ok=True)
    for part, name in (("val", "validation.csv"), ("test", "answer.csv")):
        data = list(rows(part))
        base = read_predictions(Path("outputs/offers") / name, [row[0] for row in data])
        answers = [refine(cat, msgs, base[key]) for key, cat, msgs, _ in data]
        print(part, write_checked(dest / name, data, answers, test=Path(part + ".csv")))


if __name__ == "__main__":
    main()
