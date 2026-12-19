import json
from pathlib import Path

import numpy as np

from base_scores import base, cs, cut, digest, f, owner, pool, rec, ref, v, y
from data import VS
from evaluate import decide, metric
from offer_context import resolve_offer
from qmerge import distribution
from service_context import resolve
from services import refine
from validate import write_checked

dest = Path("outputs")
full = np.zeros_like(base)
folds = []
for k in range(5):
    path = Path(f"context12/fold{k}.npz")
    if not path.exists():
        continue
    with np.load(path) as data:
        assert data["digest"].item() == digest
        z = data["scores"]
        assert np.array_equal(np.isfinite(z), (f[owner] == k) | (f[owner] < 0))
        full += pool.project(np.nan_to_num(z, nan=-np.inf), "rank")
        folds.append(k)
assert len(folds) == 5, "Train all five folds before combining predictions"
full[f[pool.chats] < 0] /= len(folds)


def run(s):
    return decide(*pool.choose(s), v, cut)


rub = run(0.7 * base + 0.3 * full)

mask = np.isin(f, folds)


def report(p):
    return {
        name: metric(y, p, v, m)
        for name, m in [("oof", mask), ("fold0", f == 0), ("val", f == -1)]
    }


stats = {"folds": folds, "ref": report(ref), "rubert": report(rub)}
testrows = [r for r, g in zip(rec, f) if g == -2]


def output(tag, p):
    stats[tag + "_format"] = write_checked(
        dest / tag / "answer.csv", testrows, p[f == -2]
    )


def improved(c, b, vert, sets):
    return all(
        stats[c][g][vert]["F1"] >= stats[b][g][vert]["F1"] for g in sets
    ) and any(stats[c][g][vert]["F1"] > stats[b][g][vert]["F1"] for g in sets)


for sub in ["rubert", "joint"]:
    (dest / sub).mkdir(exist_ok=True)
final = ref.copy()
use = [s for s in VS if improved("rubert", "ref", s, ["oof", "val"])]
for s in use:
    final[v == s] = rub[v == s]
stats["rubert_used"] = use
output("rubert", final)
# Cross-fit comparison with the CPU cascade. Keep RuBERT output available separately.
cascade_dir = dest / "cascade"
if (cascade_dir / "scores.npz").exists():
    saved = json.loads((cascade_dir / "metrics.json").read_text())
    with np.load(cascade_dir / "scores.npz") as dat:
        cpu_scores = dat["score"]
    assert cpu_scores.shape == base.shape and np.isfinite(cpu_scores).all()
    cpu_pred = decide(
        *pool.choose(0.65 * base + 0.35 * cpu_scores), v, saved["blend"]["thresholds"]
    )
    assert metric(y, cpu_pred, v, f == -1) == saved["blend"]["val"]
    stats["cascade_blend"] = report(cpu_pred)
    chosen_cpu = [
        s
        for s in ("Goods", "Transport")
        if improved("cascade_blend", "ref", s, ["oof", "val"])
        and (s not in use or improved("cascade_blend", "rubert", s, ["oof", "val"]))
    ]
    for s in chosen_cpu:
        final[v == s] = cpu_pred[v == s]
    stats["cascade_used"] = chosen_cpu
    (dest / "combined").mkdir(exist_ok=True)
    output("combined", final)
if (dest / "qscore.json").exists():
    key, qs = json.loads((dest / "qscore.json").read_text())
    docskey, docs = json.loads(Path("results/docs.json").read_text())
    assert key == docskey
    pred = base.copy()
    combined = 0.7 * base + 0.3 * full
    extra = {}
    confident = combined.copy()
    for i, di in enumerate(pool.present):
        cid = rec[di][0]
        if cid not in qs:
            continue
        dist = distribution(qs[cid])
        if set(dist) != {"NONE"} | {c[-1] for c in docs[di]["cs"]}:
            continue
        start = pool.starts[i]
        stop = pool.starts[i + 1] if i + 1 < len(pool.starts) else len(base)
        values = np.array([dist.get(s, 0.0) for s in pool.labels[start:stop]])
        pred[start:stop] = 0.7 * base[start:stop] + 0.3 * values
        combined[start:stop] = 0.7 * combined[start:stop] + 0.3 * values
        alt = max(dist, key=dist.get)
        if dist[alt] >= 0.8:
            confident[start:stop] = combined[start:stop]
        if alt not in pool.labels[start:stop] and alt != "NONE" and dist[alt] > 0.90:
            extra[di] = alt
    versions = {"qwen": run(pred), "joint_models": run(combined)}
    versions["confident"] = run(confident)
    expanded = versions["joint_models"].copy()
    for di, alt in extra.items():
        if expanded[di] == "NONE" and any(
            not m["side"] and alt in m["text"] for m in rec[di][2]
        ):
            expanded[di] = alt
    versions["expanded"] = expanded
    for name, p in versions.items():
        stats[name] = {k: r for k, r in report(p).items() if k != "oof"}
    # Preselect on fold0 alone, evaluate once against the chosen reference on val.
    chosen = max(versions, key=lambda z: stats[z]["fold0"]["Services"]["F1"])
    stats["qwen_choice"] = chosen
    stats["qwen_used"] = all(
        improved(chosen, other, "Services", ["fold0", "val"])
        for other in (["ref", "rubert"] if "Services" in use else ["ref"])
    )
    if stats["qwen_used"]:
        final[v == "Services"] = versions[chosen][v == "Services"]
    output("joint", final)
    refined = final.copy()
    context = final.copy()
    for i in np.flatnonzero(v == "Services"):
        messages = rec[i][2]
        refined[i] = refine(messages, cs[i], final[i])
        context[i] = resolve(messages, refined[i])

    offers = context.copy()
    for i in np.flatnonzero(v != "Services"):
        if cs[i]:
            offers[i] = resolve_offer(v[i], rec[i][2], context[i])
    assert np.array_equal(offers[v == "Services"], context[v == "Services"])

    # The Qwen adapter was trained on folds 1–4. Report only unseen splits.
    for tag, variant, previous in [
        ("services", refined, final),
        ("context", context, refined),
        ("offers", offers, context),
    ]:
        stats[tag] = {}
        for name, subset in [("fold0", f == 0), ("val", f == -1), ("test", f == -2)]:
            changed = int((subset & (variant != previous)).sum())
            stats[tag][name] = {"changes": changed}
            if name != "test":
                stats[tag][name].update(metric(y, variant, v, subset))
            print(tag, name, changed, stats[tag][name].get("macro"))
        # Non-Services predictions have out-of-fold scores for the full training split.
        oof = metric(y, variant, v, f >= 0)
        stats[tag]["oof_by_category"] = {
            cat: oof[cat] for cat in VS if cat != "Services"
        }
        (dest / tag).mkdir(exist_ok=True)
        output(tag, variant)
(dest / "training_metrics.json").write_text(json.dumps(stats, indent=2))
print("folds", folds, "RuBERT", use, "Qwen", stats.get("qwen_used"))
print("Ensemble before postprocessing", metric(y, final, v, f == -1))
