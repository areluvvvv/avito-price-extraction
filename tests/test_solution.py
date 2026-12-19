"""Unit tests for extraction, selection, scoring and CSV format."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from amounts import amount, comparable
from candidates import generate
from data import index_data
from decision import Pool
from evaluate import section
from validate import check


def message(text, seller=False):
    return {"side": seller, "text": text}


class Checks(unittest.TestCase):
    def test_consecutive_prices(self):
        found = {x[-1] for x in generate([message("за 2107 4000 р.")])}
        self.assertIn("4000 р", found)
        self.assertNotIn("2107 400", found)

    def test_corrections(self):
        from decision import withdrawn

        for txt, expected in [
            ("Больше 5 не дам", False),
            ("За 300 не готовы продать?", False),
            ("За 4000 не готов купить", True),
            ("Хотел 140 но могу отдать за 100", True),
        ]:
            ms = [message(txt)]
            self.assertEqual(withdrawn(ms, generate(ms)[0]), expected)
        ms = [
            message("950т могу дать"),
            message("Когда?", True),
            message("Я ошибся хотел 850"),
        ]
        self.assertTrue(withdrawn(ms, generate(ms)[0]))

    def test_scale(self):
        for raw, expected in [
            ("12,5к", 12500),
            ("1.2 млн", 1200000),
            ("13 тысяч", 13000),
            ("1 200 000", 1200000),
            ("1.500.000", 1500000),
            ("1 млн 200", 1200000),
            ("тысяч 5", 5000),
            ("шесть сотен", 600),
            ("полмиллиона рублей", 500000),
            ("две тысячи", 2000),
            ("900 тысяч", 900000),
            ("двадцать пять тысяч", 25000),
        ]:
            self.assertEqual(amount(raw), expected, raw)
        self.assertEqual(comparable("5", "–6 т.р."), 5000)

    def test_boundaries(self):
        t = "Цена 1\u00a0200 ₽ или 12,5К? " + r"2500\uD83E\uDD1D <PERSON_NAME-#3>"
        cs = generate([message(t), message("За 9999 отдам", True)])
        found = {c[-1] for c in cs}
        self.assertTrue({"1\u00a0200 ₽", "12,5К", "2500"} <= found)
        self.assertFalse({"3", "83", "9999"} & found)
        self.assertTrue(all(t[a:b] == s for _, a, b, _, _, s in cs))

    def test_no_buyer_bid(self):
        self.assertFalse(
            generate([message("За 14 тысяч отдам.", True), message("Дорого")])
        )

    def test_glued(self):
        for text, expected in [
            ("2000заберу", "2000"),
            ("350₽цена", "350₽"),
            ("бюджет 5-6 т.р.", "6 т.р."),
            ("ну максимум 13 тысяч.", "13 тысяч"),
            ("за шесть сотен", "шесть сотен"),
        ]:
            self.assertIn(expected, {c[-1] for c in generate([message(text)])})

    def test_decisions(self):
        for text, expected in [
            ("Обмен с доплатой 500 рублей?", "NONE"),
            ("Скидку 500 рублей сделаете?", "NONE"),
            ("А доставка за 500 возможна?", "NONE"),
            ("С доставкой за 5000 заберу", "5000"),
            ("Уже нашёл за 900", "NONE"),
        ]:
            rec = [("01", "Goods", [message(text)], None)]
            cs, owner, names = index_data(rec)
            pool = Pool(rec, cs, owner, names)
            top, p = pool.choose(np.where(pool.legal, 0.8, 0.0))
            self.assertEqual(top[0] if p[0] > 0.4 else "NONE", expected)

    def test_maximum(self):
        rec = [
            (
                "01",
                "Goods",
                [message("За 12 000 заберу."), message("Ну максимум 12,5к")],
                None,
            )
        ]
        cs, owner, names = index_data(rec)
        pool = Pool(rec, cs, owner, names)
        scores = np.array(
            [{"12 000": 0.6, "12,5к": 0.3}.get(s, 0.0) for s in pool.labels]
        )
        top, _ = pool.choose(scores)
        self.assertEqual(top[0], "12,5к")

    def test_metric(self):
        r = section(
            ["13 тысяч", "NONE", "8.5к", "шесть сотен", "NONE"],
            ["13 тысяч", "1 лям", "8к", "NONE", "NONE"],
        )
        self.assertEqual((r["C"], r["T"], r["P"]), (1, 3, 3))
        self.assertAlmostEqual(r["F1"], 1 / 3)
        self.assertAlmostEqual((r["F1"] + 1 + 0.5 + 0.5) / 4, 7 / 12)
        self.assertEqual(section(["12,5к"], ["12,5К"])["F1"], 0)

    def test_csv(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "test.csv"
            output = Path(d) / "answer.csv"
            with src.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["chat_id", "vertical", "payload"])
                w.writerow(["007", "Goods", json.dumps([message("За 12,5к заберу")])])
            for val in [
                '007,"12,5к"',
                "007,NONE",
                "7,NONE",
                "007,",
                "007,12,5к",
                "007,NONE\n007,NONE",
                "007,12500",
                "007,none",
            ]:
                output.write_text(
                    "chat_id,target_price\n" + val + "\n", encoding="utf-8"
                )
                if val in ['007,"12,5к"', "007,NONE"]:
                    self.assertEqual(check(output, src)["rows"], 1)
                else:
                    self.assertRaises(ValueError, check, output, src)


if __name__ == "__main__":
    unittest.main()
