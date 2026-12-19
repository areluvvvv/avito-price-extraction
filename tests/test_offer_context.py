import unittest

from offer_context import resolve_offer


def run(cat, text, prediction="NONE"):
    return resolve_offer(
        cat, [{"side": False, "text": t} for t in text.split("|")], prediction
    )


class OfferContextTest(unittest.TestCase):
    def test_calendar_and_measurements(self):
        for text in [
            "Завтра на 13:00 договоримся?",
            "Часов до 3-4",
            "Максимум 5 недель",
            "За 2-3 месяца",
            "После 19 можно посмотреть?",
        ]:
            with self.subTest(text=text):
                self.assertEqual(run("Realty", text), "NONE")

    def test_explicit_bid(self):
        self.assertEqual(run("Goods", "За 3500 купила бы"), "3500")
        self.assertEqual(run("Realty", "За 2300 000 куплю"), "2300 000")
        self.assertEqual(run("Transport", "Есть 780"), "780")

    def test_prefer_highest(self):
        self.assertEqual(run("Goods", "В идеале 8|Что можно собрать за 12?"), "12")
        self.assertEqual(
            run("Realty", "Могу предложить 12 млн|Могу предложить 10 млн"), "12 млн"
        )
        self.assertEqual(run("Transport", "За 520 заберу|540|Край"), "540")
        self.assertEqual(run("Transport", "Интересно 240–260"), "260")

    def test_specification(self):
        self.assertEqual(run("Goods", "Размер 46 есть?|Нужен именно 46", "46"), "NONE")
        self.assertEqual(
            run("Goods", "Две пачки по 10 г, за 600 отдадите?", "600"), "600"
        )

    def test_extras(self):
        self.assertEqual(run("Realty", "Поднять цену на 2т", "2т"), "NONE")
        self.assertEqual(run("Transport", "Сверху 40 доплатить", "40"), "NONE")
        self.assertEqual(
            run("Realty", "В 31 т р входит уже коммуналка?", "31 т р"), "NONE"
        )

    def test_repair_boundaries(self):
        self.assertEqual(run("Goods", "За 23' 000 отдадите?", "23"), "23' 000")
        self.assertEqual(run("Transport", "За 310 т.р. куплю"), "310 т.р.")

    def test_other_roles(self):
        self.assertEqual(
            run("Transport", "За 55 отдадите?|За 92 не продашь", "92"), "55"
        )
        self.assertEqual(run("Realty", "За 2600 не интересно, спасибо", "2600"), "NONE")
        self.assertEqual(run("Goods", "Написано 1400 руб", "1400 руб"), "NONE")
        self.assertEqual(
            run("Realty", "Могу предложить: 1. Уборка 2. Покраска"), "NONE"
        )

    def test_unchanged(self):
        self.assertEqual(run("Goods", "Продашь за 3500?", "3500"), "3500")
        self.assertEqual(run("Services", "Цена 300 дороговато", "300"), "300")
        self.assertEqual(run("Services", "За 900 купил бы"), "NONE")
        self.assertEqual(
            resolve_offer(
                "Transport", [{"side": True, "text": "За 450 заберу"}], "NONE"
            ),
            "NONE",
        )
