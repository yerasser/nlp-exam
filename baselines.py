import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import replace

from dataset import load, signature

DIRECTIONS = ("north", "east", "south", "west")


def winner(counts):
    return min(counts, key=lambda y: (-counts[y], y))


def features(x, roles):
    text = " ".join((*x.facts, x.question)).lower()
    tokens = re.findall(r"[a-z]+", text)
    if roles:
        start, end = re.findall(r"(?:from|to) the (\w+)", x.question)
        names = {start: "START", end: "GOAL"}
        tokens = [names.get(t, t) for t in tokens]
    return Counter(tuple(tokens[i:i+n]) for n in (1, 2, 3)
                   for i in range(len(tokens) - n + 1))


def naive_bayes(train, roles=False):
    priors = Counter(x.answer for x in train)
    counts = defaultdict(Counter)
    vocab = set()
    for x in train:
        grams = features(x, roles)
        counts[x.answer].update(grams)
        vocab.update(grams)
    totals = {y: sum(c.values()) + len(vocab) for y, c in counts.items()}

    def predict(x):
        grams = features(x, roles)
        scores = {y: math.log(priors[y]) + sum(
            freq * math.log((counts[y][g] + 1) / totals[y])
            for g, freq in grams.items() if g in vocab
        ) for y in sorted(priors)}
        return winner(scores)

    return predict


def symmetries():
    """Four rotations, with or without reflection."""
    for sign in (1, -1):
        for offset in range(4):
            yield {d: DIRECTIONS[(offset + sign*i) % 4]
                   for i, d in enumerate(DIRECTIONS)}


def transform(x, mapping):
    facts = tuple(re.sub(r"\b(north|east|south|west)\b",
                         lambda m: mapping[m[0]], f) for f in x.facts)
    letters = {a[0]: b[0] for a, b in mapping.items()}
    return replace(x, facts=facts, answer=x.answer.translate(str.maketrans(letters)))


def memory(train, augment=False):
    table = {}
    for x in train:
        for mapping in symmetries():
            item = transform(x, mapping)
            key = signature(item)
            if table.setdefault(key, item.answer) != item.answer:
                raise ValueError("Conflicting labels for equivalent maps")
            if not augment:
                break
    return table


def evaluate(train, test):
    majority = winner(Counter(x.answer for x in train))
    exact = memory(train)
    expanded = memory(train, augment=True)
    models = {
        "majority": lambda x: majority,
        "nb": naive_bayes(train),
        "nb_roles": naive_bayes(train, roles=True),
        "lookup": lambda x: exact.get(signature(x), majority),
        "lookup_d4": lambda x: expanded.get(signature(x), majority),
    }
    groups = {"all": [], "seen": [], "unseen": []}
    for row in test:
        x = replace(row, answer="", support=())
        key = signature(x)
        result = {name: model(x) == row.answer for name, model in models.items()}
        result["d4_hit"] = key in expanded
        groups["all"].append(result)
        groups["seen" if key in exact else "unseen"].append(result)

    output = {"fallback": majority, "train_keys": len(exact),
              "augmented_keys": len(expanded)}
    for group, rows in groups.items():
        output[group] = {"n": len(rows), "d4_hits": sum(r["d4_hit"] for r in rows)}
        for name in models:
            correct = sum(r[name] for r in rows)
            output[group][name] = dict(correct=correct,
                                       accuracy=correct / len(rows) if rows else None)
    return output


def orbit(x):
    return min(signature(transform(x, m)) for m in symmetries())


def grouped_splits(train, k=5):
    keys = [orbit(replace(x, answer="", support=())) for x in train]
    folds = {key: i % k for i, key in enumerate(sorted(set(keys)))}
    for fold in range(k):
        fit, held = [], []
        for key, row in zip(keys, train):
            (held if folds[key] == fold else fit).append(row)
        yield fit, held


def grouped_cv(train, k=5):
    """Hold out whole symmetry orbits using only the training split."""
    correct = Counter()
    sizes = []
    for fit, held in grouped_splits(train, k):
        scores = evaluate(fit, held)["all"]
        if scores["d4_hits"]:
            raise ValueError("Symmetry leakage across folds")
        sizes.append(len(held))
        correct.update({name: score["correct"] for name, score in scores.items()
                        if isinstance(score, dict)})
    return dict(orbits=len({orbit(x) for x in train}), fold_sizes=sizes, correct=dict(correct))


if __name__ == "__main__":
    data = load()
    print(json.dumps(dict(official=evaluate(**data),
                          grouped_cv=grouped_cv(data["train"])), indent=2))
