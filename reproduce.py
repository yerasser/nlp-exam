import json
import unittest
from pathlib import Path
from xml.sax.saxutils import escape

import baselines
import dataset
import evaluate_routes
import length_transfer


def chart(title, legends, rows):
    height = 105 + 64 * len(rows)
    colors = ("#2854a1", "#00796b")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {height}" '
        f'width="900" height="{height}" font-family="Arial, sans-serif" fill="#172b41">',
        f'<title>{escape(title)}</title>',
        '<rect width="100%" height="100%" fill="#f6f8fb"/>',
        f'<text x="24" y="34" font-size="23" font-weight="bold">{escape(title)}</text>',
    ]
    for x, label, color in zip((24, 395), legends, colors, strict=True):
        parts.append(f'<rect x="{x}" y="56" width="15" height="15" fill="{color}"/>')
        parts.append(f'<text x="{x+23}" y="70" font-size="17">{escape(label)}</text>')
    for i, (name, values) in enumerate(rows):
        y = 94 + i * 64
        parts.append(f'<text x="24" y="{y+25}" font-size="18">{escape(name)}</text>')
        for j, (value, color) in enumerate(zip(values, colors, strict=True)):
            top = y + 23*j
            label = f"{100*value:.1f}%".replace(".", ",")
            parts.extend([
                f'<rect x="264" y="{top}" width="532" height="15" fill="#e4eaf2"/>',
                f'<rect x="264" y="{top}" width="{532*value:.2f}" height="15" fill="{color}"/>',
                f'<text x="875" y="{top+14}" text-anchor="end" font-size="17">{label}</text>',
            ])
    return "\n".join(parts + ["</svg>", ""])


def figures(base, routes, lengths):
    cv = base["grouped_cv"]
    if routes["fold_sizes"] != cv["fold_sizes"]:
        raise ValueError("Inconsistent folds")
    n = sum(cv["fold_sizes"])
    rows = []
    for key, name in [("nb_roles", "Байес с ролями"), ("lookup", "Словарь карт"),
                      ("lookup_d4", "Словарь + симметрии")]:
        rows.append((name, [base["official"]["all"][key]["accuracy"], cv["correct"][key]/n]))
    for key, name in [("word_only", "BFS без ориентации"), ("vote", "BFS + голосование"),
                      ("mlp", "BFS + MLP")]:
        rows.append((name, [routes[key]["all"]/routes["n"]["all"],
                            sum(routes[key]["fold_correct"])/n]))
    yield "comparison", chart("Точность полного маршрута", ("Официальный тест",
                              "Проверка на отложенных семействах"), rows)
    rows = [(f"{steps} шага · {counts['n']} вопросов",
             [counts[key]/counts["n"] for key in ("word_only", "mlp")])
            for steps, counts in sorted(lengths.items())]
    yield "length", chart("Перенос с двух шагов на более длинные маршруты",
                          ("BFS без ориентации", "BFS + MLP"), rows)


def main():
    suite = unittest.defaultTestLoader.discover(".")
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    data = dataset.load()
    train = data["train"]
    base = dict(official=baselines.evaluate(**data), grouped_cv=baselines.grouped_cv(train))
    routes = evaluate_routes.experiment(**data)
    lengths = length_transfer.evaluate(train)
    for name, result in [("audit", dataset.audit(data)), ("baselines", base),
                         ("route_results", routes), ("length_results", lengths)]:
        path = Path(name + ".json")
        # JSON keys are strings even when Python counters use integer keys.
        if json.loads(json.dumps(result)) != json.loads(path.read_text(encoding="utf-8-sig")):
            raise SystemExit(f"Mismatch: {path}")
        print(f"Verified {path}")
    Path("figures").mkdir(exist_ok=True)
    for name, svg in figures(base, routes, lengths):
        path = Path("figures", name + ".svg")
        path.write_text(svg, encoding="utf-8", newline="\n")
        print(f"Generated {path}")


if __name__ == "__main__":
    main()
