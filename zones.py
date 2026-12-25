"""Compare local models on held-out IANA names with reproducible offline replay."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random

from budget import evaluate
from study import ROOT, collect_local

MODELS = ("llama3.1:8b", "qwen3.5:9b")
TASKS = {
    "label": "extract the lowercase name after the last slash, replacing underscores and hyphens with spaces",
    "compact": "extract the uppercase name after the last slash, deleting underscores and hyphens",
    "slug": "extract the lowercase name after the last slash and replace underscores with hyphens",
}


def target(task, zone):
    name = zone.rsplit("/", 1)[1]
    if task == "label":
        return name.lower().replace("_", " ").replace("-", " ")
    if task == "compact":
        return name.upper().replace("_", "").replace("-", "")
    if task == "slug":
        return name.lower().replace("_", "-")
    raise ValueError(task)


def trials():
    names = (ROOT / "zones.txt").read_text().splitlines()
    if names != sorted(set(names)) or len(names) != 418:
        raise ValueError("Unexpected zone snapshot")
    # Reserve every nested path, then sample single-level paths for a fixed holdout.
    simple = [z for z in names if z.count("/") == 1]
    Random(2026).shuffle(simple)
    pool = simple[:118]
    test = sorted(set(names) - set(pool))
    for task in TASKS:
        for seed in (19, 43, 71):
            sample = Random(seed).sample(pool, 36)
            groups = [[(z, target(task, z)) for z in split]
                      for split in (sample[:18], sample[18:], test)]
            digest = hashlib.sha256(json.dumps(groups).encode()).hexdigest()
            yield task, seed, digest, groups


def collect_pair(folder):
    folder.mkdir()
    for model in MODELS:
        print(model, flush=True)
        collect_local(folder / (model.split(":")[0] + ".jsonl"), model,
                      dataset_trials=trials, instructions=TASKS)


def replay(folder):
    comparison = {}
    for model in MODELS:
        path = folder / (model.split(":")[0] + ".jsonl")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if not records or any(r["model"] != model or not r["digest"] for r in records):
            raise ValueError(f"Unexpected model in {path}")
        results = evaluate(records, dataset_trials=trials)
        attempts = [a for r in records for a in r["attempts"]]
        costs = dict(calls=len(attempts), seconds=round(sum(a["seconds"] for a in attempts), 2),
                     prompt_tokens=sum(a["prompt_tokens"] for a in attempts),
                     generated_tokens=sum(a["tokens"] for a in attempts))
        by_task = {task: Counter() for task in TASKS}
        totals = Counter()
        for row in results:
            scores = {k: v["correct"] for k, v in row["runs"].items()}
            scores["n"] = row["runs"]["fixed"]["n"]
            by_task[row["task"]].update(scores)
            totals.update(scores)
        comparison[model] = dict(digest=records[0]["digest"], costs=costs, totals=totals,
                                 by_task=by_task, results=results)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=Path, help="Run both installed models into a NEW folder")
    mode.add_argument("--replay", type=Path, help="Verify a previously collected folder")
    args = parser.parse_args()
    folder = args.collect or args.replay or ROOT / "zone-study"
    if args.collect:
        collect_pair(folder)
    results = replay(folder)
    output = folder / "results.json"
    if args.collect:
        with output.open("x") as stream:
            print(json.dumps(results, indent=2), file=stream)
    elif results != json.loads(output.read_text()):
        raise SystemExit("Zone replay differs from saved results")
    for model, report in results.items():
        print(model, report["costs"], dict(report["totals"]))


if __name__ == "__main__":
    main()
