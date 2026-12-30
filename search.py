"""Bounded search over string programs. Test labels never enter this module."""

from collections import OrderedDict
from functools import lru_cache
from itertools import chain
import random
from time import perf_counter

from evolve import LIMIT, TOOLS, execute, improve, score, validate


@lru_cache(maxsize=8192)
def distance(a, b):
    if a == b:
        return 0
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(1 + row[-1], 1 + prev[j], prev[j - 1] + (x != y)))
    return row[-1]


def neighbors(plan):
    for i in range(len(plan)):
        yield plan[:i] + plan[i + 1 :]
        if i:
            yield plan[: i - 1] + [plan[i], plan[i - 1]] + plan[i + 1 :]
    for tool in TOOLS:
        if tool in plan:
            continue
        for i in range(len(plan) + 1):
            if len(plan) < LIMIT:
                yield plan[:i] + [tool] + plan[i:]
            if i < len(plan):
                yield plan[:i] + [tool] + plan[i + 1 :]


def gate(plans, dev, base):
    best = base
    before = score(best, dev)
    audit = []
    for candidate in plans:
        after = score(candidate, dev)
        accepted = improve(before, after)
        audit.append(dict(plan=candidate, correct=after["correct"], accepted=accepted))
        if accepted:
            best, before = candidate, after
    return best, audit


class _TrainingColumns:
    """Reuse deterministic tool prefixes within one training split only."""

    def __init__(self, inputs, max_cells=32768):
        self.inputs = inputs
        self.limit = min(256, max_cells // max(1, len(inputs)))
        self.cache = OrderedDict()
        self.calls = 0

    def apply(self, key):
        # The caller validates the entire plan before any cache lookup.
        column = self.inputs
        start = 0
        for i in range(len(key), 0, -1):
            prefix = key[:i]
            if prefix in self.cache:
                self.cache.move_to_end(prefix)
                column = self.cache[prefix]
                start = i
                break
        for i in range(start, len(key)):
            tool = TOOLS[key[i]]
            column = tuple(map(tool, column))
            self.calls += len(column)
            if self.limit:
                if len(self.cache) == self.limit:
                    self.cache.popitem(last=False)
                self.cache[key[:i+1]] = column
        return column


def optimize(train, dev, base, proposals, seed, budget=256, *, reference=False, profile=False):
    """Best-first local search with at most two validation checkpoints."""
    rng = random.Random(seed)
    frontier = {}
    visited = set()
    expanded = set()
    checkpoints = []
    start = perf_counter()
    columns = None if reference else _TrainingColumns(tuple(x for x, _ in train))

    def evaluate(plan):
        key = tuple(validate(plan))
        if key in visited or len(visited) >= budget:
            return
        visited.add(key)
        if columns is None:
            outputs = tuple(execute(plan, x) for x, _ in train)
        else:
            outputs = columns.apply(key)
        # Merge equivalent outputs on training data, preferring shorter programs.
        if outputs in frontier and len(frontier[outputs][1]) <= len(plan):
            return
        errors = [distance(actual, want) for actual, (_, want) in zip(outputs, train)]
        rank = (sum(e > 0 for e in errors), sum(errors), len(plan), key)
        frontier[outputs] = (rank, plan)

    for plan in chain([base], proposals):
        evaluate(plan)
    for limit in [budget // 2, budget]:
        while len(visited) < limit:
            choices = [
                item for item in frontier.values() if tuple(item[1]) not in expanded
            ]
            if not choices:
                break
            _, parent = min(choices)
            expanded.add(tuple(parent))
            variants = list(neighbors(parent))
            rng.shuffle(variants)
            for variant in variants:
                evaluate(variant)
                if len(visited) >= budget:
                    break
        checkpoints.append(min(frontier.values())[1])
    selected, audit = gate(checkpoints, dev, base)
    result = dict(
        selected=selected,
        audit=audit,
        evaluations=len(visited),
        seconds=perf_counter() - start,
    )
    if profile:
        naive = len(train) * sum(map(len, visited))
        result["training"] = dict(
            tool_calls=naive if reference else columns.calls,
            full_replay_calls=naive,
            prefix_limit=0 if reference else columns.limit,
        )
    return result


def collect(train, dev, base, proposer, seed, rounds=2):
    current = base
    attempts = []
    for i in range(rounds):
        errors = score(current, train)["failures"]
        if not errors:
            break
        random.Random(seed + i).shuffle(errors)
        proposal, cost = proposer(
            current, errors[:10], [a["plan"] for a in attempts], seed + i
        )
        current, audit = gate([validate(proposal)], dev, current)
        attempts.append(dict(**audit[0], **cost))
    return attempts
