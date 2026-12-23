import hashlib
import json
import re
import tarfile
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

URL = "https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz"
SHA = "84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c"
ARCHIVE = Path("babi.tar.gz")
OPPOSITE = dict(zip("nesw", "swne"))


@dataclass(frozen=True)
class Example:
    facts: tuple[str, ...]
    question: str
    answer: str
    support: tuple[int, ...]


def load():
    source = ARCHIVE
    if not source.exists():
        source = ARCHIVE.with_suffix(".part")
        urllib.request.urlretrieve(URL, source)
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA:
        raise ValueError(f"Checksum mismatch for {source}")
    if source != ARCHIVE:
        source.replace(ARCHIVE)
    with tarfile.open(ARCHIVE) as archive:
        return {split: list(parse(archive.extractfile(
            f"tasks_1-20_v1-2/en/qa19_path-finding_{split}.txt"
        ).read().decode().splitlines())) for split in ("train", "test")}


def parse(lines):
    facts = []
    for line in lines:
        index, text = line.split(" ", 1)
        if int(index) != len(facts) + 1:
            raise ValueError(line)
        if "\t" in text:
            question, answer, ids = text.split("\t")
            yield Example(tuple(facts), question, answer, tuple(map(int, ids.split())))
            facts = []
        else:
            facts.append(text)
    if facts:
        raise ValueError("Incomplete story")


def signature(example, directed=True):
    """Encode a tree rooted at the start, with the destination marked."""
    graph = defaultdict(list)
    for fact in example.facts:
        a, direction, b = re.fullmatch(
            r"The (\w+) is (north|east|south|west) of the (\w+)\.", fact
        ).groups()
        graph[b].append((direction[0], a))
        graph[a].append((OPPOSITE[direction[0]], b))
    start, end = re.fullmatch(
        r"How do you go from the (\w+) to the (\w+)\?", example.question
    ).groups()
    seen = set()

    def visit(node, parent):
        if node in seen or node not in graph:
            raise ValueError("Expected a tree")
        seen.add(node)
        children = sorted((d if directed else "", visit(other, node))
                          for d, other in graph[node] if other != parent)
        return node == end, tuple(children)

    key = visit(start, None)
    if len(seen) != len(graph) or end not in seen:
        raise ValueError("Disconnected map or missing destination")
    return key


def audit(data):
    train, test = data["train"], data["test"]
    result = {}
    for split, rows in data.items():
        result[split] = {
            "examples": len(rows),
            "facts_per_story": dict(Counter(len(x.facts) for x in rows)),
            "answers": dict(sorted(Counter(x.answer for x in rows).items())),
        }
    for name, key in [
        ("literal", lambda x: (x.facts, x.question)),
        ("map_with_directions", signature),
        ("topology", lambda x: signature(x, False)),
    ]:
        known = set(map(key, train))
        keys = list(map(key, test))
        result[name] = dict(unique_train=len(known), unique_test=len(set(keys)),
                            seen_test=sum(k in known for k in keys),
                            unseen_test=sum(k not in known for k in keys))
    return result


if __name__ == "__main__":
    print(json.dumps(audit(load()), indent=2, sort_keys=True))
