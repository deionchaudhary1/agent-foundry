"""Paired, offline timing of the reference interpreter and training prefix reuse."""

import json
from statistics import median

from search import distance, optimize
from suite import BASE, SEEDS, TASKS, examples


def compare(budget):
    times = {True: [], False: []}
    calls = {True: 0, False: 0}
    ratios = []
    for task in TASKS:
        for seed in SEEDS:
            train, dev, _ = examples(task, seed)
            # Balance which path runs first. Both start with a cold distance cache.
            for order in ((True, False), (False, True)):
                pair = {}
                for reference in order:
                    distance.cache_clear()
                    run = optimize(train, dev, BASE, [], seed, budget,
                                   reference=reference, profile=True)
                    times[reference].append(run.pop("seconds"))
                    calls[reference] += run.pop("training")["tool_calls"]
                    pair[reference] = run
                if pair[True] != pair[False]:
                    raise RuntimeError(f"Search decisions diverged for {task}/{seed}/{budget}")
                ratios.append(times[True][-1] / times[False][-1])
    return dict(
        budget=budget,
        paired_runs=len(ratios),
        reference_calls=calls[True],
        optimized_calls=calls[False],
        reference_median_ms=round(median(times[True]) * 1000, 2),
        optimized_median_ms=round(median(times[False]) * 1000, 2),
        median_paired_speedup=round(median(ratios), 2),
    )


if __name__ == "__main__":
    for budget in (256, 1024):
        print(json.dumps(compare(budget)))
