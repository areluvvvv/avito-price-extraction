"""Validation and CSV contract tests independent of all model weights."""

import csv
import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import calibrate
from data import VS, check_folds, index_data, load, rows
from evaluate import load_scores
from pool import Pool
from score import score_file
from validate import write_checked


def record(i, text, target="NONE"):
    return str(i), VS[i % 4], [{"side": False, "text": text}], target


class Splits(unittest.TestCase):
    def test_duplicates_and_overlap(self):
        train = [
            record(i, f"За {i} куплю", str(i) if i % 8 < 4 else "NONE")
            for i in range(120)
        ]
        train += [record(500, "за  20 КУПЛЮ"), record(501, "Повтор в VAL")]
        data = {
            "train": train,
            "val": [record(600, "  повтор в val ")],
            "test": [record(700, "Бюджет 500", None)],
        }
        with patch("data.rows", side_effect=data.__getitem__):
            records, folds = load()
        self.assertNotIn("501", {row[0] for row in records})
        self.assertEqual(folds[20], folds[120])
        self.assertEqual(folds[-2:].tolist(), [-1, -2])
        self.assertEqual(set(folds[:-2]), set(range(5)))

    def test_split_rejects_repeated_id_or_text(self):
        for changed in [record(1, "Другой текст"), record(2, " ПРИВЕТ ")]:
            with self.assertRaises(ValueError):
                check_folds([record(1, "Привет"), changed], np.array([3, 0]))

    def test_calibration_excludes_holdout(self):
        fold = np.repeat([0, 1, 2, 3, 4, -1, -2], 4)
        n = len(fold)
        pool = SimpleNamespace(chats=np.arange(n), labels=np.full(n, "200"))
        gold = np.array(["NONE", "200", "200", "NONE"] * 7)
        scores = {m: np.linspace(0.1, 0.9, n) for m in ("point", "rank", "neural")}

        def fit():
            return calibrate.fit(scores, pool, gold, np.full(n, "Goods"), fold)[0]

        before = fit()
        gold[fold < 0] = "NONE"
        np.testing.assert_array_equal(before, fit())
        gold[fold == 2] = "NONE"
        np.testing.assert_array_equal(before[fold == 2], fit()[fold == 2])

    def test_fold_rejects_in_sample_logits(self):
        records = [record(1, "200"), record(2, "300")]
        candidates, owner, names = index_data(records)
        pool = Pool(records, candidates, owner, names)
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            np.savez(path / "point_0.npz", scores=np.array([0.5, 0.8]), digest="abc")
            with self.assertRaisesRegex(ValueError, "fold mask"):
                load_scores(
                    "point", np.array([0, 1]), owner, pool, "abc", [0], directory=path
                )

    def test_no_candidates(self):
        records = [record(0, "Здравствуйте!"), record(1, "Торг возможен?")]
        pool = Pool(records, *index_data(records))
        top, scores = pool.choose(np.array([]))
        self.assertEqual(top.tolist(), ["NONE", "NONE"])
        self.assertEqual(scores.tolist(), [0, 0])


class CsvChecks(unittest.TestCase):
    def test_exact_f1_by_id(self):
        # The five Goods rows match the scoring example. Remaining groups have unequal sizes.
        rows = [
            ("007", "Goods", "13 тысяч", "13 тысяч"),
            ("008", "Goods", "NONE", "1 лям"),
            ("009", "Goods", "8.5к", "8к"),
            ("010", "Goods", "шесть сотен", "NONE"),
            ("011", "Goods", "NONE", "NONE"),
            ("012", "Transport", "12,5к", "12,5к"),
            ("013", "Services", "100", "100"),
            ("014", "Services", "200", "300"),
            ("015", "Realty", "9", "9"),
            ("016", "Realty", "10 млн", "10 МЛН"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ref, pred = Path(tmp) / "val.csv", Path(tmp) / "pred.csv"
            with ref.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["chat_id", "vertical", "target"])
                writer.writerows(r[:3] for r in rows)
            with pred.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["chat_id", "target_price"])
                writer.writerows((r[0], r[3]) for r in reversed(rows))
            report = score_file(ref, pred)
        self.assertEqual([report["Goods"][k] for k in ("C", "T", "P")], [1, 3, 3])
        self.assertAlmostEqual(report["macro"], 7 / 12)

    def test_failed_write_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            with open("test.csv", "w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["chat_id", "vertical", "payload"])
                writer.writerow(
                    ["007", "Goods", json.dumps([{"side": True, "text": "300"}])]
                )
            path = Path("answer.csv")
            path.write_text("unchanged", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "buyer"):
                write_checked(path, list(rows("test")), ["300"])
            self.assertEqual(path.read_text(encoding="utf-8"), "unchanged")
            self.assertFalse(Path("answer.csv.tmp").exists())

    def test_string_false_is_not_a_role(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            with open("test.csv", "w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["chat_id", "vertical", "payload"])
                writer.writerow(
                    ["007", "Goods", json.dumps([{"side": "false", "text": "300"}])]
                )
            with self.assertRaisesRegex(ValueError, "payload"):
                list(rows("test"))
