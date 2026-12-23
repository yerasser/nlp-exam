import json
from collections import Counter, defaultdict

from baselines import grouped_splits
from dataset import Example, OPPOSITE, load
from route_model import fit


def questions(facts):
    graph = defaultdict(list)
    for fact in facts:
        _, a, _, direction, _, _, b = fact.rstrip(".").split()
        graph[b].append((a, direction[0]))
        graph[a].append((b, OPPOSITE[direction[0]]))

    def walk(start, node, visited, steps):
        if len(steps) >= 3:
            question = f"How do you go from the {start} to the {node}?"
            yield Example(facts, question, ",".join(steps), ())
        for other, label in graph[node]:
            if other not in visited:
                yield from walk(start, other, visited | {other}, steps + [label])

    for start in graph:
        yield from walk(start, start, {start}, [])


def evaluate(train):
    results = defaultdict(Counter)
    for part, held in grouped_splits(train):
        models = {mode: fit(part, mode) for mode in ("vote", "mlp", "word_only")}
        for row in held:
            for x in questions(row.facts):
                counts = results[len(x.answer.split(","))]
                counts["n"] += 1
                for mode, predict in models.items():
                    counts[mode] += predict(x.facts, x.question) == x.answer
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate(load()["train"]), indent=2, sort_keys=True))
