"""Select models by category, apply context rules and export each evaluated variant."""

import json
from pathlib import Path

import numpy as np

from base_scores import BaseScores, load_base
from data import VS
from evaluate import decide, load_scores
from offer_context import resolve_offer
from qmerge import variants
from score import display, metric
from service_context import resolve
from services import refine
from validate import write_checked

DEST = Path("outputs")
FOLDS = list(range(5))


def report(data, predictions, *, with_oof=True):
    masks = {"fold0": data.fold == 0, "val": data.fold == -1}
    if with_oof:
        masks["oof"] = data.fold >= 0
    return {
        k: metric(data.target, predictions, data.vertical, m) for k, m in masks.items()
    }


def improves(candidate, reference, category, splits=("oof", "val")):
    """Require a gain on one split without losing on the other."""
    deltas = [
        candidate[key][category]["F1"] - reference[key][category]["F1"]
        for key in splits
    ]
    return min(deltas) >= 0 and max(deltas) > 0


def export(data, stats, tag, predictions):
    directory = DEST / tag
    directory.mkdir(exist_ok=True, parents=True)
    for split, source, filename in [
        (-1, "val.csv", "validation.csv"),
        (-2, "test.csv", "answer.csv"),
    ]:
        mask = data.fold == split
        rows = [r for r, keep in zip(data.records, mask, strict=True) if keep]
        result = write_checked(
            directory / filename, rows, predictions[mask], test=source
        )
        if split == -2:
            stats[tag + "_format"] = result


def cascade_prediction(data):
    path = DEST / "cascade"
    saved = json.loads((path / "metrics.json").read_text())["blend"]
    with np.load(path / "scores.npz") as archive:
        if "digest" in archive and archive["digest"].item() != data.digest:
            raise ValueError("Cascade scores belong to a different candidate index")
        scores = archive["score"]
    if scores.shape != data.scores.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid cascade scores")
    top, confidence = data.pool.choose(0.65 * data.scores + 0.35 * scores)
    pred = decide(top, confidence, data.vertical, saved["thresholds"])
    evaluated = metric(data.target, pred, data.vertical, data.fold == -1)
    if any(evaluated[v] != saved["val"][v] for v in VS):
        raise ValueError("Recomputed cascade scores differ from the saved run")
    return pred


def select_models(data: BaseScores, stats):
    full = load_scores(
        "rank",
        data.fold,
        data.pool.owner,
        data.pool,
        data.digest,
        directory=Path("context12"),
        filename="fold{k}.npz",
    )
    mixed = 0.7 * data.scores + 0.3 * full
    rubert = data.choose(mixed)
    stats["ref"] = report(data, data.prediction)
    stats["rubert"] = report(data, rubert)
    selected = data.prediction.copy()
    reference = dict.fromkeys(VS, "ref")

    for name, tag, categories, prediction in [
        ("rubert", "rubert", VS, rubert),
        ("cascade", "combined", ("Goods", "Transport"), cascade_prediction(data)),
    ]:
        key = "cascade_blend" if name == "cascade" else "rubert"
        if key not in stats:
            stats[key] = report(data, prediction)
        used = []
        for v in categories:
            if all(
                improves(stats[key], stats[other], v) for other in {"ref", reference[v]}
            ):
                mask = data.vertical == v
                selected[mask] = prediction[mask]
                used.append(v)
                reference[v] = key
        stats[name + "_used"] = used
        stats[tag + "_selected"] = report(data, selected)
        export(data, stats, tag, selected)

    # Qwen was trained on folds 1–4. Rank the mixtures on fold 0 only.
    options, single_order = variants(data, mixed)
    # Diagnostic only. Do not select a new model after seeing the ablation.
    stats["single_order"] = report(data, single_order, with_oof=False)
    for name, pred in options.items():
        stats[name] = report(data, pred, with_oof=False)
    chosen = max(options, key=lambda k: stats[k]["fold0"]["Services"]["F1"])
    stats["qwen_choice"] = chosen
    stats["qwen_used"] = all(
        improves(stats[chosen], stats[other], "Services", ("fold0", "val"))
        for other in {"ref", reference["Services"]}
    )
    if stats["qwen_used"]:
        mask = data.vertical == "Services"
        selected[mask] = options[chosen][mask]
        reference["Services"] = chosen
    stats["selected"] = reference
    stats["joint"] = report(data, selected, with_oof=False)
    export(data, stats, "joint", selected)
    return selected


def contextual_predictions(data, joint):
    services = joint.copy()
    context = joint.copy()
    for i in np.flatnonzero(data.vertical == "Services"):
        messages = data.records[i][2]
        services[i] = refine(messages, data.candidates[i], joint[i])
        context[i] = resolve(messages, services[i])
    yield "services", services
    yield "context", context

    offers = context.copy()
    for i in np.flatnonzero(data.vertical != "Services"):
        if data.candidates[i]:
            offers[i] = resolve_offer(data.vertical[i], data.records[i][2], context[i])
    yield "offers", offers


def main():
    data = load_base()
    stats = {"folds": FOLDS}
    joint = select_models(data, stats)
    previous = joint
    for name, predictions in contextual_predictions(data, joint):
        summary = report(data, predictions, with_oof=False)
        summary["test"] = {}
        for split, mask in [
            ("fold0", data.fold == 0),
            ("val", data.fold == -1),
            ("test", data.fold == -2),
        ]:
            summary[split]["changes"] = int((mask & (predictions != previous)).sum())
        # Only the three non-Services branches have five held-out folds.
        oof = metric(data.target, predictions, data.vertical, data.fold >= 0)
        summary["oof_by_category"] = {v: oof[v] for v in VS if v != "Services"}
        stats[name] = summary
        export(data, stats, name, predictions)
        previous = predictions
    (DEST / "training_metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("Selected models", stats["selected"])
    display(stats["offers"]["val"])


if __name__ == "__main__":
    main()
