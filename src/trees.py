"""Dialogue features and two CatBoost objectives with group-aware folds."""

import re
import time
from collections import Counter

import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker

from amounts import amount, comparable, numeric_features
from candidates import CORE, clean
from data import OUT, VS, fingerprint, index_data, load
from meaning import additional
from signals import comparison, none_rows

RX = [
    re.compile(s)
    for s in (
        r"\bза\b",
        r"\bдо\b",
        r"\bот\b",
        r"\bпо\b",
        r"\bна\b",
        r"отда|отд[оа]|отпуст|отдат|отдашь",
        r"заб[ие]|беру|возьм|брал|куп|выкуп|брать|покуп",
        r"прод[ае]|прода|рассмотр|устро|отпуст",
        r"предл[оа]|пред[оа]л|предл[ао]г|предл[ао]ж",
        r"готов|могу|могли|можно|получится|смож|возмож|интересно|реально",
        r"кра[ий]|бюдж|предел|потолок|макс|лимит|располага|рассчит|расчет|не больше|не более|больше нет|есть только",
        r"торг|уступ|договор|скин|подвин|сойдет|обсуди|сойдем|сойд[её]м",
        r"цен|стои|сумм|ден[ье]г|руб|расцен|оплат|плат[ие]",
        r"сегодня|завтра|сразу|сейчас|налич|приед|подъед|вые[зх]|нал\b|самов",
        r"достав|пересыл|транспор|курьер|авито|отправк",
        r"скид|скин|сброс|минус|доплат|обмен|меняю|допл[оа]|разниц|скид",
        r"ипотек|залог|комис|рассроч|взнос|платеж|кредит|коммунал|счетчик",
        r"пробег|год|метр|куб|этаж|комн|штук|размер|литр|объем|площ|квадрат|км|час|дней|соток|ремонт|длина|ширин",
        r"телефон|адрес|номер|дом |улиц|позвон|времен|сколько|какая|какой|подскаж|скажите|у вас",
        r"\?|？",
        r"мало|нет\b|дорог|дешев|не интерес|не отдам|без торга|ок\b|забирай|соглас|устраив|приезжа|хорошо|не готов|не могу",
        r"тыс|₽|руб|млн|миллион|лям|\d[ткр]\b",
        r"бюджет на услугу до|бюджет до",
        r"здравствуйте|добрый|привет|доброго",
        r"туда|через|буду|подъеду|встреч|дата|числ|время|запис|занят|свобод|прием|начало",
    )
]


def flags(s):
    return [int(bool(rx.search(s))) for rx in RX]


def features(v, ms, cs):
    """Dialogue features first, then candidate, boundary and local context features."""
    if not cs:
        return []
    ts = [clean(m["text"]).lower().replace("ё", "е") for m in ms]
    sel = " ".join(s for m, s in zip(ms, ts) if m["side"])
    buy = " ".join(s for m, s in zip(ms, ts) if not m["side"])
    values = [comparable(s, ms[i]["text"][b : b + 30]) for i, a, b, _, _, s in cs]
    relative = list(comparison(ms, cs, values))
    semantic = list(additional(ms, cs, values))
    numerical = list(numeric_features(cs, ms))
    freq = Counter(x[-1] for x in cs)
    mx = max(values)
    sellers = [amount(t[0]) for t in CORE.finditer(sel)]
    starts = Counter((i, a) for i, a, *_ in cs)
    ends = Counter((i, b) for i, a, b, *_ in cs)
    num_msg = sorted(set(x[0] for x in cs))
    base = (
        [int(v == k) for k in VS]
        + [
            len(ms),
            len(buy),
            len(sel),
            len(cs),
            len(freq),
            len(starts),
            len(sellers),
            len(num_msg),
            mx,
            int("задача составлена" in buy),
            int("бюджет на услугу" in buy),
        ]
        + flags(buy)
    )
    F = []
    for j, (i, a, b, end, level, raw) in enumerate(cs):
        s = ts[i]
        left_text = s[:a]
        r = s[b:]
        cand = s[a:b]
        u = s[end:b]
        digits = re.sub(r"\D", "", cand)
        prev = next((ts[k] for k in range(i - 1, -1, -1) if ms[k]["side"]), "")
        nxt = next((ts[k] for k in range(i + 1, len(ms)) if ms[k]["side"]), "")
        last = next((ts[k] for k in range(i - 1, -1, -1) if not ms[k]["side"]), "")
        num = values[j]
        f = base + [
            len(s),
            len(s.strip()),
            len(left_text.strip()),
            len(r.strip()),
            len(cand),
            i,
            i / len(ms),
            len(ms) - i,
            j,
            len(cs) - j,
            j / len(cs),
            i == num_msg[-1],
            i == num_msg[0],
            freq[raw],
            starts[i, a],
            ends[i, b],
            level,
            len(digits),
            num,
            num == mx,
            num / max(1, mx),
            num in sellers,
            num / max(1, max(sellers, default=0)),
            num / max(1, sellers[-1] if sellers else 0),
            len(digits) - len(digits.rstrip("0")),
            digits.startswith("0"),
            1900 <= num <= 2030,
            num <= 31,
            num % 5 == 0,
            num % 100 == 0,
            len(u),
            bool(u),
            bool(u.strip()),
            cand[-1] == ".",
            cand.isdigit(),
            "," in cand,
            "." in cand,
            " " in cand,
            cand in sel,
            cand in nxt,
            cand in prev,
        ]
        for pat in [r"ты|т|к", r"руб|р|₽", r"мл|мил|лям", r"\.", r"^\s", r"[₽$€]"]:
            f.append(bool(re.search(pat, u)))
        for pat in [
            r"^\s*(?:ты[сщ]|млн|миллион|лям|₽|руб|[ктрм]\b|т\.?р)",
            r"^\s*[.?!]?(?:\s*$|\n)",
            r"^\s*[?]",
            r"^\s*[-–—]\s*\d",
            r"^\s*[:.,/]\d",
            r"^\s*(?:км|кг|шт|месяц|лет|год|г\b|мин|час|этаж|м2|м²|кв|дн|см|мм|сот|дек|янв|фев|март|апр|мая|ию|авг|сен|окт|ноя|%|х\d)",
            r"^\s*(?:отда|уступ|заб|беру|предл|готов|возьм|край|можно|прод|интерес|договор)",
            r"^\s*(?:тыс|тр|руб|к\b|т\b|₽|р\b|млн|тыщ)",
            r"^\d",
            r"^[а-яa-z]",
            r"^\s*\.",
            r"^\s*\n",
        ]:
            f.append(bool(re.search(pat, r)))
        for pat in [
            r"\bза\s*$",
            r"\bдо\s*$",
            r"\bот\s*$",
            r"\bпо\s*$",
            r"\bна\s*$",
            r"\bв\s*$",
            r"[-–—]\s*$",
            r"\d\s*[-–—]\s*$",
            r"\d[:.,/ ]\s*$",
            r"[а-яa-z]$",
            r"бюджет на услугу до:\s*-?\s*$",
            r"\b(?:за|до|максимум|бюджет|предлагаю|предложить|дам|отдам|есть|только|сумм[ау]|тысяч)\s*[:=-]?\s*$",
            r"\d\s*$",
        ]:
            f.append(bool(re.search(pat, left_text)))
        f += (
            flags(left_text[-42:])
            + flags(r[:42])
            + flags(prev[-100:])
            + flags(nxt[:100])
            + flags(last[-80:])
        )
        F.append(f + numerical[j] + semantic[j] + relative[j])
    assert len(base) == 40
    return F


def train(mode, X, owner, names, records, fold, digest, out, start):
    y = np.array([r[3] for r in records], object)
    n = len(names)
    index = np.arange(n)
    if mode == "rank":
        docs, starts = np.unique(owner, return_index=True)
        a = none_rows(X, starts)
        X = np.c_[np.vstack([X, a]), np.r_[np.zeros(n), np.ones(len(a))]].astype("f")
        owner = np.r_[owner, docs]
        names = np.r_[names, np.full(len(a), "NONE", dtype=object)]
        order = owner.argsort(kind="stable")
        owner = owner[order]
        X = X[order]
        names = names[order]
        index = np.argsort(order)[:n]
    target = (names == y[owner]).astype(int)
    valid = np.bincount(owner, weights=target, minlength=len(y)) > 0
    for k in range(5):
        a = (fold[owner] != k) & (fold[owner] >= 0)
        b = (fold[owner] == k) | (fold[owner] < 0)
        pars = dict(
            iterations=420 if mode == "point" else 315,
            depth=6,
            learning_rate=0.072 if mode == "point" else 0.088,
            l2_leaf_reg=3,
            thread_count=5,
            allow_writing_files=False,
            verbose=False,
            random_seed=42 + k,
        )
        if mode == "rank":
            a &= valid[owner]
            model = CatBoostRanker(loss_function="QuerySoftMax", **pars).fit(
                X[a], target[a], group_id=owner[a]
            )
            pred = model.predict(X[b])
            # Convert to log odds relative to the NONE logit, which comes last per group.
            groups = owner[b]
            last = np.r_[np.diff(groups) != 0, True]
            pred -= np.repeat(pred[last], np.diff(np.r_[0, np.flatnonzero(last) + 1]))
        else:
            model = CatBoostClassifier(**pars).fit(X[a], target[a])
            pred = model.predict(X[b], prediction_type="RawFormulaVal")
        full = np.full(len(X), np.nan, dtype="f")
        full[b] = pred
        model.save_model(str(out / f"{mode}_{k}.cbm"))
        np.savez_compressed(out / f"{mode}_{k}.npz", scores=full[index], digest=digest)
        print(mode, k, "elapsed", round(time.time() - start, 2), flush=True)


def tree_logits(mode, k, X, owner, directory=OUT):
    if mode == "point":
        m = CatBoostClassifier()
        m.load_model(str(directory / f"point_{k}.cbm"))
        return m.predict(X, prediction_type="RawFormulaVal")
    m = CatBoostRanker()
    m.load_model(str(directory / f"rank_{k}.cbm"))
    starts = np.unique(owner, return_index=True)[1]
    empty = none_rows(X, starts)
    z = m.predict(
        np.c_[np.vstack([X, empty]), np.r_[np.zeros(len(X)), np.ones(len(empty))]]
    )
    return z[: len(X)] - np.repeat(z[len(X) :], np.diff(np.r_[starts, len(X)]))


def feature_matrix(records, candidates):
    return np.asarray(
        [f for r, c in zip(records, candidates) for f in features(r[1], r[2], c)],
        dtype="f",
    )


def train_trees(out=OUT):
    """Fit both objectives in their own directory and return the shared candidate index."""
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    records, fold = load()
    candidates, owner, names = index_data(records)
    X = feature_matrix(records, candidates)
    assert len(X) == len(owner) and np.isfinite(X).all()
    print(X.shape, "build time", time.time() - start, flush=True)
    digest = fingerprint(records, owner, names)
    for mode in ("point", "rank"):
        train(mode, X, owner, names, records, fold, digest, out, start)
    return records, fold, candidates, owner, names, digest


if __name__ == "__main__":
    train_trees()
