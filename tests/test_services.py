import unittest

from candidates import generate
from services import refine
from qmerge import distribution


def select(text, prediction="NONE"):
    messages = [{"side": False, "text": text}]
    return refine(messages, generate(messages), prediction)


class ServicesTest(unittest.TestCase):
    def test_explicit_intent(self):
        self.assertEqual(select("Куплю 17т на детали"), "17т")
        self.assertEqual(select("3к. Бюджет."), "3к")

    def test_secondary_prices(self):
        self.assertEqual(select("Хочу кредит + - 800000", "800000"), "NONE")
        self.assertEqual(select("900-нет, дороговато", "900"), "NONE")
        self.assertEqual(select("На рынке 5000, отдам за 4200", "4200"), "4200")

    def test_seller(self):
        messages = [{"side": True, "text": "Мой бюджет 1200"}]
        self.assertEqual(refine(messages, generate(messages), "NONE"), "NONE")

    def test_order(self):
        pair = (["NONE", "5к"], [1, 3])
        reverse = (["5к", "NONE"], [10, 8])
        self.assertEqual(distribution([pair]), distribution([pair, reverse]))
