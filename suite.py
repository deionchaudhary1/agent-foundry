"""Reproducible benchmark of fixed, model, symbolic and hybrid workflows."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from urllib.request import urlopen
from evolve import score, propose, validate
from search import collect, gate, optimize

TASKS = {
    "mail": "extract lowercase account IDs, drop plus tags and domains, and normalize separator runs to one dot",
    "catalog": "make uppercase inventory codes without whitespace, dashes or underscores, keeping all digits",
    "slug": "make lowercase URL slugs with a single dash between words",
    "file": "extract lowercase filenames without directories, query strings or the final extension, replacing underscores with spaces",
}
SEEDS = [113, 271, 409]
BASE = ["trim", "lower"]
BUDGET = 256


def examples(task, seed, test_size=60):
    rng = random.Random(seed)
    groups = []
    for split, n in enumerate((18, 18, test_size)):
        data = []
        for i in range(n):
            a = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=5)).capitalize()
            b = rng.choice(["Map", "Lab", "Suite", "Viz", "West"]) + str(
                rng.randrange(100)
            )
            held = split == 2
            if task == "file":
                ext = (
                    rng.choice([".jsonl", ".tar", ".JPEG"])
                    if held
                    else rng.choice([".csv", ".pdf", ".md"])
                )
                parent = f"/{a}/assets/v2/" if held else "inbox/"
                basename = a + ("." if held and i % 2 else "") + "_" + b
                raw = (
                    parent
                    + basename
                    + ext
                    + ("?dl=1.0" if held else "?x=2" if i % 2 else "")
                )
                want = basename.lower().replace("_", " ")
            elif task == "mail":
                sep = (
                    rng.choice(["-._", "__-", ".._"])
                    if held
                    else rng.choice([".", "_", "-", "..", "__", "--"])
                )
                raw = (
                    a
                    + sep
                    + b
                    + (
                        "+opt@post.test"
                        if held
                        else ["", "@ex.test", "+dev@ex.test"][i % 3]
                    )
                )
                want = a.lower() + "." + b.lower()
            elif task == "slug":
                sep = (
                    rng.choice([" -_", "_ -", "--_ "])
                    if held
                    else rng.choice([" ", "  ", "_", "-", "__", "--"])
                )
                raw = sep.join([a, b, "Beta"] if held else [a, b])
                want = "-".join([a, b, "Beta"] if held else [a, b]).lower()
            else:
                sep = (
                    rng.choice(["_ -", "-__", " _- "])
                    if held
                    else rng.choice([" ", "_", "-", ""])
                )
                raw = a + sep + b
                want = (a + b).upper()
            data.append((" " + raw + " " if i % 2 else raw, want))
        groups.append(data)
    return groups


def evaluate(task, seed, attempts):
    train, dev, test = examples(task, seed)
    plans = [validate(a["plan"]) for a in attempts]
    direct, audit = gate(plans, dev, BASE)
    runs = {
        "fixed": dict(selected=BASE),
        "model": dict(selected=direct, audit=audit),
        "search": optimize(train, dev, BASE, [], seed, BUDGET),
        "hybrid": optimize(train, dev, BASE, plans, seed, BUDGET),
    }
    for run in runs.values():
        result = score(run["selected"], test)
        run.update(
            correct=result["correct"],
            n=result["n"],
            example_error=next(iter(result["failures"]), None),
        )
    return dict(
        task=task,
        seed=seed,
        attempts=attempts,
        runs=runs,
        data_sha256=hashlib.sha256(json.dumps([train, dev, test]).encode()).hexdigest(),
    )


def summary(records):
    return {
        method: sum(r["runs"][method]["correct"] for r in records)
        for method in ("fixed", "model", "search", "hybrid")
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true")
    p.add_argument("--model", default="llama3.1:8b")
    p.add_argument(
        "--report", type=Path, default=Path(__file__).with_name("benchmark.json")
    )
    args = p.parse_args()
    if args.live:
        if args.report.exists():
            p.error("Choose a new --report path to preserve the reference run")
        with urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as response:
            tags = {
                m["name"]: m["digest"]
                for m in json.load(response)["models"]
                if "cloud" not in m["name"] and not m.get("remote_host")
            }
        if args.model not in tags:
            p.error("Install a local model first")
        report = dict(
            model=args.model, digest=tags[args.model], budget=BUDGET, records=[]
        )
    else:
        report = json.loads(args.report.read_text())
        if report["budget"] != BUDGET:
            p.error("Unexpected search budget")
    records = []
    for task, instruction in TASKS.items():
        for seed in SEEDS:
            if args.live:
                attempts = collect(
                    *examples(task, seed)[:2],
                    BASE,
                    lambda *a: propose(args.model, *a, task=instruction),
                    seed,
                )
            else:
                attempts = report["records"][len(records)]["attempts"]
            row = evaluate(task, seed, attempts)
            records.append(row)
            print(task, seed, summary([row]), flush=True)
            if args.live:
                report.update(records=records, correct=summary(records))
                args.report.write_text(json.dumps(report, indent=2) + "\n")
            else:
                expected = report["records"][len(records) - 1]
                for obj in (expected, row):
                    for run in obj["runs"].values():
                        run.pop("seconds", None)
                if expected != row:
                    p.error(f"Replay differs at {task}/{seed}")
    if report["correct"] != summary(records) or len(report["records"]) != len(records):
        p.error("Summary mismatch")
    print(summary(records), "of", len(records) * 60)


if __name__ == "__main__":
    main()
