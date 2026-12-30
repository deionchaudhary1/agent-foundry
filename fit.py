"""Fit a workflow from reviewed before/after pairs, or apply it to a text stream."""

import argparse
import csv
import json
from pathlib import Path
import sqlite3
import sys
from urllib.request import urlopen

from batch import audit_files
from evolve import execute, propose, validate, score
from search import collect, optimize


def read_pairs(path):
    groups = {"train": [], "dev": []}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), 2):
            split, x, y = (row.get(k) for k in ("split", "raw", "expected"))
            if (
                split not in groups
                or not x
                or y is None
                or x in seen
                or max(len(x), len(y)) > 128
            ):
                raise ValueError(
                    f"Invalid split, missing, oversized or duplicate input on line {i}"
                )
            seen.add(x)
            groups[split].append((x, y))
    if not all(groups.values()):
        raise ValueError("Include both train and dev examples")
    return groups["train"], groups["dev"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    learn = sub.add_parser("learn")
    learn.add_argument("pairs", type=Path)
    learn.add_argument("--out", type=Path, required=True)
    learn.add_argument("--budget", type=int, default=256)
    learn.add_argument("--reference", action="store_true",
                       help="Replay every candidate row by row without prefix reuse")
    learn.add_argument("--model", help="Optional exact local Ollama tag")
    learn.add_argument(
        "--task", default="transform the examples according to the demonstrated format"
    )
    apply = sub.add_parser("apply")
    apply.add_argument("workflow", type=Path)
    batch = sub.add_parser("batch", help="Preview or export identifier collisions in a CSV")
    batch.add_argument("workflow", type=Path)
    batch.add_argument("csv", type=Path, nargs="+", help="Ordered CSV files sharing one ID namespace")
    batch.add_argument("--column", required=True)
    batch.add_argument("--out", type=Path, help="Write ready and review files to a NEW directory")
    args = parser.parse_args()
    try:
        if args.mode in ("apply", "batch"):
            plan = validate(json.loads(args.workflow.read_text())["selected"])
            if args.mode == "batch":
                summary = audit_files(plan, args.csv, args.column, args.out)
                print(json.dumps(summary))
                return int(summary["review"] > 0)
            for line in sys.stdin:
                print(execute(plan, line.rstrip("\r\n")))
            return
        if not 4 <= args.budget <= 5000:
            parser.error("Use a budget from 4 to 5000")
        train, dev = read_pairs(args.pairs)
        attempts = []
        base = []
        if args.model:
            with urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as response:
                tags = {
                    m["name"]
                    for m in json.load(response)["models"]
                    if not m.get("remote_host") and "cloud" not in m["name"]
                }
            if args.model not in tags:
                parser.error("Choose an installed local model")
            attempts = collect(
                train,
                dev,
                base,
                lambda *a: propose(args.model, *a, task=args.task),
                113,
            )
        run = optimize(
            train, dev, base, [a["plan"] for a in attempts], 113, args.budget,
            reference=args.reference, profile=True,
        )
        run.update(
            model=args.model,
            attempts=attempts,
            dev_size=len(dev),
            dev_correct=score(run["selected"], dev)["correct"],
        )
        with args.out.open("x") as f:
            json.dump(run, f, indent=2)
        print(run["selected"], "validation", run["dev_correct"], "/", len(dev))
    except (ValueError, OSError, TypeError, KeyError, csv.Error, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
