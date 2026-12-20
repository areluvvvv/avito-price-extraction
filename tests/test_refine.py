import unittest

from refine import refine


def predict(category, price, *messages):
    turns = [
        {"side": text.startswith(">"), "text": text.removeprefix(">")}
        for text in messages
    ]
    return refine(category, turns, price)


class RefineTest(unittest.TestCase):
    def test_preserve_group_separators_and_currency(self):
        for sep in ("  ", "\u00a0\u00a0", "\u202f "):
            bid = "24" + sep + "500₽"
            with self.subTest(sep=sep):
                self.assertEqual(
                    predict("Goods", "24", f"Готов забрать за {bid}."), bid
                )

    def test_do_not_join_masked_numbers(self):
        self.assertEqual(predict("Goods", "24", "Куплю за 24 <PHONE> 000₽"), "24")

    def test_seller_only(self):
        self.assertEqual(
            predict("Transport", "NONE", "Уступите?", ">190 наличными", "Дорого"),
            "NONE",
        )

    def test_later_ceiling_and_short_notation(self):
        self.assertEqual(
            predict("Transport", "270 000", "За 270 000?", ">330", "300 мой максимум"),
            "300",
        )

    def test_smaller_second_bid(self):
        self.assertEqual(predict("Goods", "5200", "За 5800?", "5200?"), "5800")

    def test_reference_and_actual_offer(self):
        self.assertEqual(
            predict("Goods", "6500", "На Авито такие за 6500 отдают"), "NONE"
        )
        self.assertEqual(
            predict(
                "Goods", "6500", "На Авито такие за 6500 отдают", "За 6500 и я куплю"
            ),
            "6500",
        )

    def test_unrelated_amounts(self):
        for text in (
            "До конца 2028 готов рассмотреть",
            "Высота 3,5 максимум",
            "Автосалон даст 800 максимум",
        ):
            with self.subTest(text=text):
                self.assertEqual(predict("Transport", "NONE", text), "NONE")

    def test_rent(self):
        self.assertEqual(
            predict("Realty", "38 тыс + КУ", "Возможно 38 тыс + КУ?"), "38 тыс"
        )
        self.assertEqual(predict("Realty", "54000", "За 54000/мес?"), "54000/мес")
        self.assertEqual(predict("Realty", "36к", "За 36к я в отеле поживу."), "NONE")

    def test_resale_and_buyback(self):
        ad = "Распродаю остатки, всё отдам за 9400"
        self.assertEqual(predict("Services", "9400", ad), "NONE")
        self.assertEqual(
            predict("Services", "9400", ">Выкуп техники, назовите цену", ad), "9400"
        )

    def test_exchange(self):
        self.assertEqual(
            predict(
                "Goods",
                "3800",
                "Обмен интересен?",
                ">Доплата 5000",
                "Давайте хотя бы 3800",
            ),
            "NONE",
        )
