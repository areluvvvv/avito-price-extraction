"""Recover direct offers and exclude non-price mentions outside Services."""

import re
from dataclasses import dataclass

from amounts import amount
from candidates import CORE, PREFIX, SUFFIX, clean
from decision import EXTRA_LEFT, EXTRA_RIGHT, REPORTED_LEFT

# A separate pass leaves the span order of the trained models untouched.
GROUPS = r"(?:\d{1,3}['’]\s+\d{3}|\d{4}\s+\d{3}|\d{3}\s+00(?=\s+руб))(?!\d)"
TYPO = r"\s*(?:ми+л+и+о+н(?:а|ов)?|тисч\w*(?: рублей)?|[хx] тыс\.?\s*руб\.?)\b"
VALUE = re.compile(
    rf"(?:{PREFIX.pattern})|(?<!\d)(?:{GROUPS}|{CORE.pattern})(?:{TYPO}|{SUFFIX.pattern})?",
    re.I,
)
MEASURE = re.compile(
    r"^\s*(?:см|мм|м²|м2|км|кг|шт\w*|год\w*|лет|числа|недел\w*|месяц\w*|раз|января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря|дн\w*|час\w*|мин\w*|сот\w*|кв\b|телефон\w*|квартир\w*|мест\w*|человек\w*|комнат\w*)\b",
    re.I,
)
OFFER_LEFT = re.compile(
    r"(?:\b(?:могу|готов[аы]?|можем)\s+(?:предложить|заплатить|дать|платить|купить|забрать)"
    r"|\b(?:заберу|я бы взял|можно купить|продайте мне)\b[^.!?\d]{0,20}(?:\d+\s+\w+\s+)?за"
    r"|\b(?:бюджет|мой максимум|на руках|у нас есть|наскр[её]б|насобирал[аи]?|в пределах|есть наличными|мой потолок)"
    r"|\b(?:предлагаю|предлагаем|дам|даю))\s*(?:за (?:не[её] )?|до |это |вот |по )?[:–-]?\s*$",
    re.I,
)
OFFER_RIGHT = re.compile(
    r"^\s*[,!.-]?\s*(?:я |мы |сегодня |завтра |сейчас |щас |прямо |сразу |готов[аы]? |могу |приеду |бы |реально )*"
    r"(?:куплю|беру|возьму|заберу|приобрету|отдадите|отдали бы|продадите|"
    r"купил[аи]? бы|взял[аи]? бы|забрал[аи]? бы|приобр[её]л бы|думал[аи]? взять|"
    r"меня устраивает|устроит|будете согласны|будет интересн\w*|было бы интересно|"
    r"сможем договориться|договоримся|обсуждаемо|расс?матриваете|рассмотрите|"
    r"наскребу|наберу|можно посмотреть|смогу дать|предлагаю|смогу предложить|могу предложить|"
    r"(?:это |но это )?(?:прям |мой )?(?:потолок|край|максимум)|ни вам н[еи] мне)\b",
    re.I,
)
RANGE = re.compile(r"\s*[-–—]\s*")
OFFER_RANGE = re.compile(
    r"\b(?:интересно|могу за|за|до|в пределах|бюджет|рассчитываю на|предлагаю)\s*$",
    re.I,
)
SWAP = re.compile(r"\b(?:обмен\w*|меняю|доплат\w*)\b", re.I)


@dataclass(frozen=True)
class Mention:
    raw: str
    left: str
    right: str
    index: int


def mentions(text, index):
    visible = clean(text)
    for m in VALUE.finditer(visible):
        raw = m[0]
        if raw != text[m.start() : m.end()]:
            continue
        if not re.search(r"(?:т|млн)\s*\.\s*р\.$", raw, re.I):
            raw = raw.rstrip(".")
        yield Mention(
            raw, visible[: m.start()].lower(), visible[m.end() :].lower(), index
        )


def invalid(item, cat, history):
    """Reject explicit refusals, references, product attributes and extra charges."""
    left, right = item.left, item.right
    if (
        EXTRA_LEFT.search(left)
        or EXTRA_RIGHT.match(right)
        or REPORTED_LEFT.search(left)
    ):
        return True
    if (
        re.match(
            r"\s*(?:не ?интересн[оа]|мне дорого|дорого для меня|выходит за рамки бюджета|(?:уже |это )?(?:очень )?дорог(?:о|овато)|не тяну|не осилю)\b",
            right,
        )
        and "?" not in right
    ):
        return True
    if re.search(
        r"\b(?:написано|указано|поднять цену на|увеличить цену на|обычно максимум|скинете|сбросите|сколько просите за|почему цена|почему за|вы хотите|за что (?:вы |там )?(?:просите )?|первый взнос|залог|не хватает|в объявлении)\s*$",
        left,
    ):
        return True
    if re.match(
        r"\s*(?:за что|за\s+что\?|окончательная\s*\?|доплатить|(?:вы )?просите\?|застройщик продавал|в цене уступить|уступите на |скинете на )",
        right,
    ):
        return True
    if re.match(r"\s*предлагали", right) and re.search(
        r"вы мне|смотрел|ранее|продавал", left
    ):
        return True
    if cat == "Goods":
        if re.search(
            r"\b(?:размер\w*|стельк\w*|рост|талия(?: точно)?|в наличии|забирай[ .,!]+продашь за|какие варианты за)\s*$",
            left,
        ):
            return True
        if re.match(
            r"\s*(?:(?:они )?подойдут|како(?:й|го) (?:возраст|роста|размер)|в наличии\s*\?)",
            right,
        ):
            return True
    if cat == "Realty":
        if re.search(
            r"\b(?:сейчас платим|снимаю за|взнос|камиссия|комиссия|с пв|вы получите|могу доплачивать|продавали за|был же)\s*$",
            left,
        ):
            return True
        if re.match(
            r"\s*(?:мы взяли|продают|это (?:будет|с )|если не ошибаюсь|и вс[её] или|за одну комнату или)",
            right,
        ):
            return True
        if left.strip() in {"", "в", "уже в"} and re.match(
            r"\s*входит (?:уже )?(?:ку|коммунал)", right
        ):
            return True
        if re.search(r"\b(?:по сч[её]тчикам|коммунал\w*)\b", history) and re.search(
            r"в связи с чем|почему|с чего", right
        ):
            return True
        if (
            left.strip() == "это"
            and right.strip() == "?"
            and re.search(r"какая цена|сколько стоит", history)
        ):
            return True
    if cat in ("Realty", "Transport"):
        if re.match(
            r"\s*(?:продал бы|выставл\w* буду|не продашь|ваша крайняя цена|готов\w* .{0,26}доплатить)\b",
            right,
        ):
            return True
        if re.search(r"\b(?:если бы|была бы|был бы) не бит\w*\s*$", left):
            return True
        if re.search(r"сколько.{0,27}\d+ или\s*$", left) and re.search(
            "за сколько отдадите", history
        ):
            return True
        if SWAP.search(history) and (
            re.match(r"\s*\+\s*[а-яa-z]", right)
            or re.search(
                r"сколько (?:вы )?готовы доплатить|с доплатой|к доплате", history
            )
            and "мог бы предложить" in right
        ):
            return True
    return False


def offer(item, cat, history, next_text):
    """Decide whether a mention can recover a missing price."""
    left, right = item.left, item.right
    if (
        invalid(item, cat, history)
        or MEASURE.match(right)
        or re.search(
            r"\b(?:не могу|не готов\w*|предлагают|за доставку)\b.{0,12}$", left
        )
    ):
        return False
    if re.search(
        r"(?:\d:|\d-|\b(?:залог|авито оценка|взнос|доплату|пачек|упаковок|скидку|время|все|всё|высота|часов|вы за|первый взнос|автосалон даст)\b.{0,13})$",
        left,
    ):
        return False
    if re.search(
        r"\b(?:как будто|первый взнос|по времени|созвон|год[аы]?|в рассрочку от|часов)\b",
        left[-45:],
    ) and not re.search(r"\bза\s*$", left):
        return False
    if re.match(
        r"\s*(?:за него в таком виде|это край будет|продавал|я уже купил|покупал|предлагали|продают|скидк|сделал бы|в месяц буду|плат[её]ж)",
        right,
    ):
        return False
    if re.match(r"\s*можно посмотреть", right) and (
        cat == "Realty" or re.search(r"\b(?:в|после|или) $", left)
    ):
        return False
    if left.endswith((":", "-")) or re.match(r":\d", right) or item.raw == "00":
        return False
    if re.match(r"\s*[-–—]\s*\d", right):
        return False
    if re.match(r"тысяч[иу]? за \d", item.raw, re.I) and left.strip(" .!?") in {
        "ну",
        "",
    }:
        return True
    if re.search(
        r"(?:в месяц|по времени|высота|площадь|на .{0,6}число)", right[:15]
    ) and not re.search(r"(?:за|по|платить)\s*$", left):
        return False
    if (
        cat == "Goods"
        and re.match(r"\s*(?:договоримся|возьму|заберу|наберу)\b", right)
        and not re.search(r"\b(?:за|на|по)\s*$", left)
    ):
        return False
    if (
        cat == "Realty"
        and re.search(r"\b(?:в идеале|максимум)\s*$", left)
        and len(item.raw) < 2
    ):
        return False
    # Avoid reading the first item of a numbered list as an offer.
    if left.rstrip().endswith(":") and re.match(r"\.\s+\D", right):
        return False
    if re.search(r"\b(?:давайте мне|готов[аы]? купить \d+ \w+) за\s*$", left):
        return True
    if cat == "Goods" and re.search(
        r"\bчто (?:получится|можно (?:собрать|купить|взять)) за\s*$", left
    ):
        return True
    if OFFER_LEFT.search(left) or OFFER_RIGHT.match(right):
        return True
    if re.search(
        r"\b(?:бюджет|максимум|потолок|крайне|край|в идеале|подумайте)\s*$", left
    ):
        return True
    if (
        not left.strip()
        and not right.strip(" .!?")
        and re.fullmatch(r"край|потолок|максимум", next_text.strip(" .!?"))
    ):
        return True
    if re.search(
        r"\b(?:могу|готов[аы]?|можем|думал[аи]?|давайте)\s+за\s*$", left
    ) and not re.search(r"\b(?:доплат\w*|скидк\w*)", right):
        return True
    if cat == "Realty":
        return bool(
            re.search(r"\b(?:в сторону|на лето|будет цена|готовы платить)\s*$", left)
            and re.search(
                r"торг|сним\w*|сда[её]\w*|длительный срок|аренд\w*|договор", history
            )
        )
    if cat == "Transport":
        return bool(
            re.fullmatch(r"(?:есть|у меня есть)\s*", left.strip())
            and len(item.raw) >= 3
            and not right.strip(" .!?")
        )
    return False


def resolve_offer(cat, messages, prediction):
    """Only override a selected span if all its occurrences are non-offers."""
    if cat == "Services":
        return prediction
    all_text = " ".join(clean(m["text"]).lower() for m in messages)
    buyers = [m["text"] for m in messages if not m["side"]]
    uses = []
    seen = []
    offers = []
    for j, text in enumerate(buyers):
        found = list(mentions(text, j))
        for k, it in enumerate(found):
            seen.append(it)
            if it.raw == prediction:
                uses.append(it)
            if (
                prediction != "NONE"
                and it.raw.startswith(prediction)
                and len(it.raw) > len(prediction)
                and re.search(r"['’]\s+\d{3}|ми+л+и+о+н\b", it.raw, re.I)
            ):
                return it.raw
            following = buyers[j + 1].lower() if j + 1 < len(buyers) else ""
            range_end = (
                k > 0
                and RANGE.fullmatch(
                    it.left[len(found[k - 1].left) + len(found[k - 1].raw) :]
                )
                and OFFER_RANGE.search(found[k - 1].left)
                and not MEASURE.match(it.right)
                and not re.search(
                    r"\b(?:часов|числа|взнос|плат[её]ж|год[аы]?|увеличить|купить целую)\b",
                    it.left[-30:],
                )
                and not re.search(
                    r"^\s*(?:продают|самокат|в продаже|(?:щас|сейчас) .{0,30}продают)",
                    it.right,
                )
                and not invalid(it, cat, all_text)
            )
            if range_end or offer(it, cat, all_text, following):
                offers.append(it)
    if (
        cat == "Goods"
        and prediction.isdigit()
        and any(re.search(r"размер\w*\s*$", it.left) for it in uses)
        and all(re.search(r"(?:размер\w*|нужен именно)\s*$", it.left) for it in uses)
    ):
        return "NONE"
    if prediction != "NONE" and (
        not uses or not all(invalid(it, cat, all_text) for it in uses)
    ):
        return prediction
    if not offers:
        return "NONE"
    best = max(offers, key=lambda x: amount(x.raw))
    # Prefer the same offer with an explicit scale if the buyer states available funds.
    if best.raw.isdigit():
        for other in seen:
            if re.fullmatch(best.raw + r"[кk]", other.raw, re.I) and re.search(
                r"у меня (?:щас |сейчас )?$", other.left
            ):
                return other.raw
    for other in seen:
        if other.index <= best.index:
            continue
        if (
            re.fullmatch(r"\s*(?:ну )?", other.left)
            and not other.right.strip(" .?!")
            and re.search(r"\bмлн\b", other.raw, re.I)
        ):
            if "бюджет" in all_text or re.search(r"\d мл$", best.raw, re.I):
                if amount(other.raw) >= amount(best.raw):
                    return other.raw
    return best.raw
