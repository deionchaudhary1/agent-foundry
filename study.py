"""Collect local proposals separately from the offline budget study."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import string
from urllib.request import urlopen

from evolve import propose
from search import collect
from suite import BASE, TASKS, examples

ROOT = Path(__file__).resolve().parent
SEEDS = (607, 719, 821, 929, 1031)
FAMILIES = {
    **TASKS,
    "handle": "extract the uppercase handle after the last slash, dropping query parameters and digits",
    "package": "make a lowercase package identifier with one dot between components separated by dashes or underscores",
    "region": "extract an uppercase region code before @ without digits or dashes",
    "route": "strip the query string and file extension from the entire lowercase path, retaining directories",
    "title": "turn dashed or underscored labels into uppercase words separated by one space",
    "document": "extract the uppercase base document identifier without directories, file extension or dots, preserving digits",
}


def dataset(task, seed):
    if task in TASKS:
        return examples(task, seed, test_size=200)
    if task not in FAMILIES:
        raise ValueError(task)
    rng = random.Random(seed)
    groups = []
    for split, size in enumerate((18, 18, 200)):
        held = split == 2
        group = []
        for i in range(size):
            a = "".join(rng.choices(string.ascii_letters, k=6))
            b = rng.choice(["East", "Zone", "West", "City", "Works"])
            number = str(rng.randint(100, 999) if held else rng.randint(1, 9))
            sep = rng.choice(["-_", "__-", "-_-"] if held else ["-", "_", "--", "__"])
            parent = f"/{b}/v.2/{number}/" if held else "docs/"
            ext = ".jsonl" if held else rng.choice([".csv", ".md"])
            query = "?page=2.5&lang=en" if held else ("?v=1" if i % 2 else "")
            if task == "handle":
                raw, want = parent + a + number + query, a.upper()
            elif task == "package":
                parts = [a, b, number] if held else [a, b + number]
                raw, want = sep.join(parts), ".".join(parts).lower()
            elif task == "region":
                raw = a + ("--" if held else "-") + number + "@" + b + ".test"
                want = a.upper()
            elif task == "route":
                raw, want = parent + a + ext + query, (parent + a).lower()
            elif task == "title":
                parts = [a, b, "API"] if held else [a, b]
                raw, want = sep.join(parts), " ".join(parts).upper()
            else:
                raw = parent + a + (".." if held else ".") + number + ext
                want = (a + number).upper()
            group.append((" " + raw + " " if i % 3 else raw, want))
        groups.append(group)
    return groups


def trials():
    for task in FAMILIES:
        for seed in SEEDS:
            groups = dataset(task, seed)
            digest = hashlib.sha256(json.dumps(groups).encode()).hexdigest()
            yield task, seed, digest, groups


def collect_local(output, model, *, dataset_trials=trials, instructions=FAMILIES):
    with urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as response:
        tags = {m["name"]: m["digest"] for m in json.load(response)["models"]
                if not m.get("remote_host") and not m.get("remote_model")
                and "cloud" not in m["name"].lower()}
    if not tags.get(model):
        raise ValueError("An installed local model is required")
    with output.open("x") as stream:
        for task, seed, digest, (train, dev, _) in dataset_trials():
            attempts = collect(
                train, dev, BASE,
                lambda *args: propose(model, *args, task=instructions[task]), seed,
            )
            row = dict(task=task, seed=seed, data_sha256=digest, model=model,
                       digest=tags[model], attempts=attempts)
            print(json.dumps(row), file=stream, flush=True)
            print(task, seed, len(attempts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="llama3.1:8b")
    args = parser.parse_args()
    collect_local(args.output, args.model)
