"""Prepare the training prompts and both inference orders for Services."""

import random
from collections import Counter
from pathlib import Path

from common import NONE, dump, labels, read
from prompts import choices, encode, letters, prompts, tokenizer

LIMIT = 1536


def build_views(tok, docs):
    rng = random.Random(42)
    training, evaluation, reverse = [], [], []
    stats = Counter()
    for doc in docs:
        if doc["v"] != "Services" or not doc["cs"]:
            continue
        training_row = doc["f"] > 0
        if training_row and doc["y"] not in labels(doc) + [NONE]:
            stats["train_missing_target"] += 1
            continue
        for ids, options, cut in prompts(tok, doc, limit=LIMIT, tta=not training_row):
            if not training_row:
                destination = reverse if options[-1] == NONE else evaluation
                if cut and destination is evaluation:
                    stats["evaluation_truncated"] += 1
                destination.append([doc["id"], ids, options])
                continue
            if cut:
                stats["train_truncated"] += 1
                continue
            if rng.random() < 0.5:
                options = options[::-1]
                ids, _ = encode(tok, doc, choices(doc, options), LIMIT - 1)
            correct = doc["y"] if doc["y"] in options else NONE
            training.append([ids, len(options), options.index(correct)])
    rng.shuffle(training)
    stats.update(train=len(training), evaluation=len(evaluation), reverse=len(reverse))
    return training, evaluation, reverse, stats


def main():
    digest, docs = read()
    tok = tokenizer(str(Path("qwen").resolve()))
    abc = letters(tok)
    training, evaluation, reverse, stats = build_views(tok, docs)
    dump("qdata.json", [digest, abc, training, evaluation])
    dump("reverse.json", reverse)
    dump("outputs/prompt_counts.json", stats)
    print(dict(stats))


if __name__ == "__main__":
    main()
