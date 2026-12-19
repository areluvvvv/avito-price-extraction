"""Build the validation tables from a completed run. No Stepik labels are used."""

import json
from pathlib import Path

from data import VS
from score import score_file


def main():
    base = json.loads(Path("runs/metrics.json").read_text())
    full = json.loads(Path("outputs/training_metrics.json").read_text())
    print("| Модель | Goods | Realty | Services | Transport | Macro-F1 |")
    print("|---|---:|---:|---:|---:|---:|")
    for key, name in [
        ("point", "CatBoostClassifier"),
        ("rank", "CatBoostRanker"),
        ("trees", "CatBoost, среднее двух моделей"),
        ("neural", "RuBERT-tiny2"),
        ("global", "CatBoost и RuBERT-tiny2"),
        ("hybrid", "С калибровкой"),
        ("rubert", "С RuBERT-base по категориям"),
        ("combined", "С каскадом CatBoost"),
        ("joint", "С Qwen в Services"),
        ("context", "С правилами в Services"),
        ("offers", "С проверкой остальных категорий"),
    ]:
        if key in base:
            result = base[key]["val"]
        else:
            result = score_file("val.csv", f"outputs/{key}/validation.csv")
            summary = full[key + "_selected" if key in ("rubert", "combined") else key][
                "val"
            ]
            if any(summary[v] != result[v] for v in VS):
                raise ValueError(
                    f"{key}: saved predictions disagree with training metrics"
                )
        values = [result[v]["F1"] for v in VS] + [result["macro"]]
        print("| " + name + " | " + " | ".join(f"{n:.5f}" for n in values) + " |")

    print("\n| Services | Фолд 0 | Валидация |")
    print("|---|---:|---:|")
    for key in ["ref", "rubert", "qwen", "joint_models", "single_order", "confident"]:
        print(
            f"| {key} | {full[key]['fold0']['Services']['F1']:.5f} | {full[key]['val']['Services']['F1']:.5f} |"
        )


if __name__ == "__main__":
    main()
