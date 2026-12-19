"""Run the CatBoost branch end to end using only generated messages in a temporary directory."""

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def fixture(path, offset, count):
    labelled = path.name != "test.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["chat_id", "vertical", "payload"] + (["target"] if labelled else [])
        )
        for n in range(offset, offset + count):
            category = ["Goods", "Realty", "Services", "Transport"][n % 4]
            positive = n % 8 < 4
            price = f"{500 + n},5к"
            messages = [
                {"side": True, "text": "За 900 отдам."},
                {
                    "side": False,
                    "text": f"Могу предложить {price}."
                    if positive
                    else f"Скидку {n} сделаете?",
                },
            ]
            row = [f"{n:05}", category, json.dumps(messages, ensure_ascii=False)]
            if labelled:
                row.append(price if positive else "NONE")
            writer.writerow(row)


def run(directory, script, *args):
    return subprocess.check_output(
        [sys.executable, SRC / script, *args], cwd=directory, text=True
    )


def main():
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        fixture(work / "train.csv", 1, 120)
        fixture(work / "val.csv", 121, 24)
        fixture(work / "test.csv", 145, 24)
        run(work, "cpu.py")
        out = work / "outputs/cpu"
        expected = json.loads((out / "metrics.json").read_text())["val"]
        got = json.loads(
            run(work, "score.py", "val.csv", out / "validation.csv", "--json")
        )
        if got != expected:
            raise RuntimeError("The scoring CLI disagrees with training metrics")
        # Remove labelled inputs before testing inference.
        (work / "train.csv").unlink()
        (work / "val.csv").unlink()
        run(work, "cpu.py", "--predict")
        run(work, "validate.py", out / "predictions.csv")
        if (out / "predictions.csv").read_bytes() != (out / "answer.csv").read_bytes():
            raise RuntimeError("Predictions changed after reloading the saved trees")
        print("CPU round trip passed")


if __name__ == "__main__":
    main()
