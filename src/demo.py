"""Illustrate the real candidate generator and context rules without model weights."""

from candidates import generate
from offer_context import resolve_offer
from service_context import resolve
from services import refine


def explain(category, turns):
    messages = [{"side": side, "text": text} for side, text in turns]
    candidates = generate(messages)
    # Start at NONE so that only a rule can recover a price in this demo.
    if category == "Services":
        price = resolve(messages, refine(messages, candidates, "NONE"))
    else:
        price = resolve_offer(category, messages, "NONE") if candidates else "NONE"
    return list(dict.fromkeys(c[-1] for c in candidates)), price


EXAMPLES = [
    (
        "Goods",
        [
            (False, "За 12 тысяч заберу."),
            (True, "Могу за 14."),
            (False, "Мой максимум 12,5к."),
        ],
    ),
    (
        "Transport",
        [(False, "Торг возможен?"), (True, "За 650 тысяч отдам."), (False, "Дорого.")],
    ),
    ("Realty", [(False, "Бюджет 40–45 тысяч")]),
    ("Services", [(True, "Какая у вас цена?"), (False, "Мой бюджет 3500 рублей")]),
    ("Goods", [(False, "Скидку 500 рублей сделаете?")]),
]


if __name__ == "__main__":
    print("Демонстрация поиска и правил без обученных моделей")
    for category, turns in EXAMPLES:
        print(f"\n{category}")
        for seller, text in turns:
            print("  Продавец  " if seller else "  Покупатель", text)
        candidates, price = explain(category, turns)
        print("  Кандидаты ", ", ".join(repr(c) for c in candidates) or "—")
        print("  По правилам", price)
