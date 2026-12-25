"""Offline paired comparisons. No model calls during replay."""
import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

from evolve import TOOLS, score, validate
from search import gate, optimize
from study import BASE, FAMILIES, ROOT, trials

BUDGETS = (64, 256)


def validate_record(record, task, seed, digest, dev):
    if (record["task"], record["seed"], record["data_sha256"]) != (task, seed, digest):
        raise ValueError(f"Trial mismatch at {task}/{seed}")
    attempts = record["attempts"]
    if not 1 <= len(attempts) <= 2:
        raise ValueError("Expected one or two proposals")
    plans = [validate(row["plan"]) for row in attempts]
    direct, audit = gate(plans, dev, BASE)
    for decision, attempt in zip(audit, attempts):
        if any(attempt[key] != value for key, value in decision.items()):
            raise ValueError(f"Validation mismatch at {task}/{seed}")
    return direct, plans


def evaluate(records, *, dataset_trials=None):
    if len({(r["model"], r["digest"]) for r in records}) != 1:
        raise ValueError("Expected one model revision")
    results = []
    for row, (task, seed, digest, groups) in zip(records, (dataset_trials or trials)(), strict=True):
        train, dev, test = groups
        direct, plans = validate_record(row, task, seed, digest, dev)
        # Collection stops after round one only when the accepted program
        # already solved training. Detect truncated proposal histories.
        first, _ = gate(plans[:1], dev, BASE)
        expected_rounds = 2 if score(first, train)["failures"] else 1
        if len(plans) != expected_rounds:
            raise ValueError(f"Incomplete or unexpected rounds at {task}/{seed}")
        runs = {"fixed": dict(selected=BASE), "model": dict(selected=direct)}
        rng = Random(seed)
        random_starts = [rng.sample(list(TOOLS), len(plan)) for plan in plans]
        for budget in BUDGETS:
            for name, starts in (("search", []), ("random", random_starts), ("hybrid", plans)):
                run = optimize(train, dev, BASE, starts, seed, budget)
                run.pop("seconds")
                if run["evaluations"] != budget:
                    raise ValueError("Search budgets differ")
                runs[f"{name}_{budget}"] = run
        # All selections are final before consulting any held-out labels.
        for run in runs.values():
            result = score(run["selected"], test)
            run.update(correct=result["correct"], n=result["n"],
                       first_error=next(iter(result["failures"]), None))
        results.append(dict(task=task, seed=seed, runs=runs))
    return results


def summarize(results):
    totals = Counter()
    by_task = {task: Counter() for task in FAMILIES}
    for row in results:
        scores = {k: v["correct"] for k, v in row["runs"].items()}
        by_task[row["task"]].update(scores)
        totals.update(scores)
    paired = {}
    for budget in BUDGETS:
        def gain(scores):
            return scores[f"hybrid_{budget}"] - scores[f"search_{budget}"]
        diffs = [gain({k: v["correct"] for k, v in r["runs"].items()}) for r in results]
        family_rates = []
        for task, counts in by_task.items():
            n = sum(r["runs"]["fixed"]["n"] for r in results if r["task"] == task)
            family_rates.append(100 * gain(counts) / n)
        # Keep correlated seeds and templates together when resampling families.
        rng = Random(441)
        boot = sorted(mean(rng.choices(family_rates, k=len(family_rates))) for _ in range(10000))
        paired[str(budget)] = dict(
            wins=sum(x > 0 for x in diffs), ties=diffs.count(0),
            losses=sum(x < 0 for x in diffs), mean_pp=mean(family_rates),
            family_bootstrap_95_pp=[boot[249], boot[9749]],
        )
    return dict(n=sum(r["runs"]["fixed"]["n"] for r in results),
                totals=totals, by_task=by_task, paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposals", type=Path, default=ROOT / "proposals.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "budget-results.json")
    parser.add_argument("--write", action="store_true", help="Create a new results file")
    args = parser.parse_args()
    records = [json.loads(line) for line in args.proposals.read_text().splitlines()]
    attempts = [a for row in records for a in row["attempts"]]
    start = perf_counter()
    results = evaluate(records)
    print("Offline replay seconds", round(perf_counter() - start, 2))
    summary = summarize(results)
    costs = dict(calls=len(attempts), seconds=round(sum(a["seconds"] for a in attempts), 2),
                 tokens=sum(a["tokens"] for a in attempts))
    output = dict(model=records[0]["model"], digest=records[0]["digest"],
                  proposal_cost=costs, summary=summary, results=results)
    if args.write:
        with args.output.open("x") as f:
            json.dump(output, f, indent=2)
            f.write("\n")
    elif json.loads(args.output.read_text()) != output:
        parser.error("Saved results disagree with replay")
    print(json.dumps(dict(costs=costs, **summary), indent=2))


if __name__ == "__main__":
    main()
