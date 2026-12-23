import json

from baselines import grouped_splits
from dataset import load, signature
from route_model import fit


def score(model, rows):
    return sum(model(x.facts, x.question) == x.answer for x in rows)


def experiment(train, test):
    known = set(map(signature, train))
    splits = list(grouped_splits(train))
    groups = {"all": test, "seen": [x for x in test if signature(x) in known],
              "unseen": [x for x in test if signature(x) not in known]}
    results = {"n": {name: len(rows) for name, rows in groups.items()},
               "fold_sizes": [len(held) for _, held in splits]}
    for mode in ("word_only", "vote", "mlp"):
        model = fit(train, mode)
        results[mode] = {name: score(model, rows) for name, rows in groups.items()}
        results[mode]["fold_correct"] = [score(fit(part, mode), held)
                                         for part, held in splits]
    return results


if __name__ == "__main__":
    print(json.dumps(experiment(**load()), indent=2))
