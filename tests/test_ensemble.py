import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from demo import EXAMPLES, explain
from ensemble import contextual_predictions, improves
from errors import error_kind
from prepare_q import build_views
from qmerge import distribution


class Choices(unittest.TestCase):
    def test_logit_offsets_and_letter_order(self):
        forward = [["NONE", "12к", "15к"], [1, 3, 2]]
        reverse = [["15к", "12к", "NONE"], [12, 13, 11]]
        self.assertEqual(distribution([forward]), distribution([forward, reverse]))

    def test_invalid_views(self):
        for views in [
            [],
            [(["10"], [1])],
            [(["NONE"], [np.nan])],
            [(["NONE", "10"], [0])],
            [(["NONE", "10", "10"], [1, 2, 3])],
        ]:
            with self.subTest(views=views), self.assertRaises(ValueError):
                distribution(views)

    def test_train_and_inference_ids(self):
        def fake_prompts(tok, doc, limit, tta):
            yield [doc["f"]], ["NONE", "200"], False

        docs = [
            dict(
                id=str(fold),
                v="Services",
                f=fold,
                cs=[(0, "200")],
                y="200" if fold > 0 else None,
            )
            for fold in (-2, -1, 0, 1, 2, 3, 4)
        ]
        with (
            patch("prepare_q.prompts", fake_prompts),
            patch("prepare_q.encode", return_value=([1], False)),
        ):
            train, evaluation, _, _ = build_views(None, docs)
        self.assertEqual(len(train), 4)
        self.assertTrue(all(tokens[0] > 0 for tokens, _, _ in train))
        self.assertEqual({row[0] for row in evaluation}, {"0", "-1", "-2"})


class Ensemble(unittest.TestCase):
    def test_selection_rejects_regressions_and_ties(self):
        def scores(oof, val):
            return {"oof": {"Goods": {"F1": oof}}, "val": {"Goods": {"F1": val}}}

        ref = scores(0.8, 0.8)
        self.assertFalse(improves(ref, ref, "Goods"))
        self.assertFalse(improves(scores(0.9, 0.7), ref, "Goods"))
        self.assertTrue(improves(scores(0.8, 0.9), ref, "Goods"))

    def test_demo_cases(self):
        self.assertEqual(
            [explain(*example)[1] for example in EXAMPLES],
            ["12,5к", "NONE", "45 тысяч", "3500 рублей", "NONE"],
        )

    def test_context_does_not_pass_seller_quotes(self):
        messages = [
            {"side": True, "text": "За 15 тысяч отдам."},
            {"side": False, "text": "Дорого."},
        ]
        data = SimpleNamespace(
            vertical=np.array(["Services", "Goods"]),
            candidates=[[], []],
            records=[("0", "Services", messages, None), ("1", "Goods", messages, None)],
        )
        result = dict(contextual_predictions(data, np.array(["NONE", "NONE"], object)))
        self.assertEqual(result["offers"].tolist(), ["NONE", "NONE"])
        self.assertEqual(result["offers"][0], result["context"][0])

    def test_error_partition(self):
        messages = [{"side": False, "text": "За 12,5к заберу"}]
        self.assertEqual(
            error_kind(messages, "12500", "12,5к"), "target_absent_from_buyer"
        )
        self.assertEqual(error_kind(messages, "12,5к", "12,5"), "nested_strings")
        self.assertEqual(error_kind(messages, "NONE", "12,5к"), "extra")
        self.assertEqual(error_kind(messages, "12,5к", "NONE"), "abstained")
