import unittest

from service_context import resolve


def dialog(*lines):
    return [{"side": line.startswith("S "), "text": line[2:]} for line in lines]


class ServiceContextTest(unittest.TestCase):
    def test_short_answer(self):
        for price in ["1,6", "35т/р", "15 500 руб", "3800₽"]:
            messages = dialog("S Ваша цена?", "B <IMAGE>", "B " + price)
            self.assertEqual(resolve(messages, "NONE"), price)

    def test_measurement(self):
        self.assertEqual(
            resolve(dialog("S Сколько квадратов?", "B 80"), "NONE"), "NONE"
        )

    def test_split_counteroffer(self):
        self.assertEqual(
            resolve(dialog("S Могу за 8 тыс", "B 6", "B Готов"), "NONE"), "6"
        )

    def test_scale(self):
        messages = dialog("B Примете за 18к?", "S Нет", "B За 18 не возьмёте?")
        self.assertEqual(resolve(messages, "18"), "18к")

    def test_history(self):
        messages = dialog("B В прошлом году бюджет 12к", "B Сейчас готов заплатить 12к")
        self.assertEqual(resolve(messages, "12к"), "12к")
        self.assertEqual(resolve(messages[:1], "12к"), "NONE")

    def test_alternative(self):
        messages = dialog(
            "B Нашла более выгодное предложение", "S По какой цене?", "B За 43"
        )
        self.assertEqual(resolve(messages, "43"), "NONE")

    def test_seller_quote(self):
        messages = dialog("S Цена 9000", "B За 4500 это нормально", "B 9000 дорого")
        self.assertEqual(resolve(messages, "9000"), "4500")

    def test_courier(self):
        messages = dialog("B Сколько берёт курьер?", "B 550р доставка", "B Да, за 550")
        self.assertEqual(resolve(messages, "550"), "NONE")
        self.assertEqual(resolve(dialog("B Доставка за 550 устроит"), "550"), "550")

    def test_declined_offer(self):
        messages = dialog("B Интересует ноутбук 18000₽?", "S За такую цену нет")
        self.assertEqual(resolve(messages, "NONE"), "18000₽")

    def test_reject_seller_only(self):
        messages = dialog("B Сколько?", "S Могу предложить 1000", "B Дорого")
        self.assertEqual(resolve(messages, "NONE"), "NONE")

    def test_negation(self):
        messages = dialog("B Не могу предложить 3000")
        self.assertEqual(resolve(messages, "NONE"), "NONE")

    def test_unrelated_numbers(self):
        messages = dialog("S За 12500", "B За 2000 это нормально", "B Мой бюджет 2500")
        self.assertEqual(resolve(messages, "2500"), "2500")

    def test_no_implicit_price_from_ambiguous_units(self):
        messages = dialog("S Цена?", "B 5 кг")
        self.assertEqual(resolve(messages, "NONE"), "NONE")
