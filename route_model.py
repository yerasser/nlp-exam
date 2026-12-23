import math
import random
import re
from collections import Counter, defaultdict, deque


def path(facts, question):
    graph = defaultdict(list)
    for fact in facts:
        a, word, b = re.fullmatch(r"The (\w+) is (\w+) of the (\w+)\.", fact).groups()
        graph[a].append((b, (word, 0)))
        graph[b].append((a, (word, 1)))
    start, goal = re.fullmatch(r"How do you go from the (\w+) to the (\w+)\?", question).groups()
    queue = deque([start])
    parent = {start: None}
    while queue:
        node = queue.popleft()
        if node == goal:
            steps = []
            while node != start:
                node, edge = parent[node]
                steps.append(edge)
            return steps[::-1]
        for target, edge in graph[node]:
            if target not in parent:
                parent[target] = node, edge
                queue.append(target)
    raise ValueError("No route")


def supervision(train, oriented=True):
    counts = defaultdict(Counter)
    for row in train:
        edges = path(row.facts, row.question)
        for edge, label in zip(edges, row.answer.split(","), strict=True):
            counts[edge if oriented else edge[0]][label] += 1
    return counts


def learned_labels(counts, seed=42, epochs=100, width=8):
    """One-hot input, tanh hidden layer, softmax. Full-batch cross entropy."""
    rng = random.Random(seed)
    labels = sorted(set().union(*counts.values()))
    total = sum(sum(c.values()) for c in counts.values())

    def vector():
        return [rng.uniform(-0.5, 0.5) for _ in range(width)]

    # A one-hot input selects one row of the first weight matrix.
    inputs = {key: vector() for key in sorted(counts)}
    output = [vector() for _ in labels]

    def forward(key):
        hidden = [math.tanh(v) for v in inputs[key]]
        scores = [sum(a*b for a, b in zip(hidden, w)) for w in output]
        exp = [math.exp(s - max(scores)) for s in scores]
        return hidden, [e / sum(exp) for e in exp]

    for _ in range(epochs):
        grad = [[0.0]*width for _ in labels]
        for key, weights in inputs.items():
            hidden, probs = forward(key)
            freq = counts[key]
            errors = [(p*sum(freq.values()) - freq[y])/total for p, y in zip(probs, labels)]
            for j, h in enumerate(hidden):
                back = sum(e*w[j] for e, w in zip(errors, output))
                weights[j] -= (1-h*h)*back
                for g, e in zip(grad, errors):
                    g[j] += e*h
        for w, g in zip(output, grad):
            for j in range(width):
                w[j] -= g[j]
    return {key: labels[max(range(len(labels)), key=forward(key)[1].__getitem__)]
            for key in inputs}


def fit(train, mode="mlp"):
    oriented = mode != "word_only"
    counts = supervision(train, oriented)
    if mode == "mlp":
        table = learned_labels(counts)
    elif mode in ("vote", "word_only"):
        table = {key: min(c, key=lambda y: (-c[y], y)) for key, c in counts.items()}
    else:
        raise ValueError(mode)

    def predict(facts, question):
        return ",".join(table.get(edge if oriented else edge[0], "?")
                        for edge in path(facts, question))

    return predict
