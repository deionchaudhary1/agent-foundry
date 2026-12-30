from pathlib import Path
import tempfile
import unittest

from fit import read_pairs
from search import collect, optimize
from suite import TASKS, SEEDS, examples


class SearchTests(unittest.TestCase):
    def test_holdout(self):
        for task in TASKS:
            for seed in SEEDS:
                train, dev, test = examples(task, seed)
                self.assertEqual(
                    len({x for x, y in train + dev + test}), len(train + dev + test)
                )
                seen = []

                def proposer(plan, errors, history, seed):
                    seen.extend((e["raw"], e["want"]) for e in errors)
                    return ["trim"], {}

                collect(train, dev, [], proposer, seed)
                self.assertTrue(seen and set(seen) <= set(train))

    def test_no_validation_regression(self):
        run = optimize(
            [("a", "A"), ("b", "B")],
            [("c", "C"), ("d", "d"), ("e", "E")],
            [],
            [["upper"]],
            1,
            20,
        )
        self.assertEqual(run["selected"], [])
        self.assertLessEqual(run["evaluations"], 20)

    def test_learn(self):
        train, dev = read_pairs(Path(__file__).with_name("example.csv"))
        run = optimize(train, dev, [], [], 113)
        self.assertTrue(any(a["accepted"] for a in run["audit"]))
        from evolve import execute

        self.assertEqual(execute(run["selected"], " Mix_23 "), "mix.23")

    def test_duplicate(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "bad.csv"
            p.write_text("split,raw,expected\ntrain,a,A\ndev,a,A\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_pairs(p)

    def test_reference_equivalence(self):
        from suite import BASE
        for task in TASKS:
            for seed in SEEDS:
                train, dev, _ = examples(task, seed)
                starts = [["trim", "upper"], ["trim", "upper", "trim"]]
                args = (train, dev, BASE, starts, seed, 256)
                old = optimize(*args, reference=True, profile=True)
                new = optimize(*args, profile=True)
                self.assertLess(new["training"]["tool_calls"], old["training"]["tool_calls"])
                for key in ("selected", "audit", "evaluations"):
                    self.assertEqual(new[key], old[key], (task, seed))

    def test_untrusted_plans_still_rejected(self):
        pairs = [(" a ", "a")]
        for bad in (["trim", "unknown"], ["trim"] * 7, ("trim",)):
            with self.assertRaisesRegex(ValueError, "Invalid tool plan"):
                optimize(pairs, pairs, [], [["trim"], bad], 1)

    def test_prefix_eviction_and_isolation(self):
        from search import _TrainingColumns
        from evolve import execute
        raw = ("  Åß_9  ", "", "A_1", ".a.")
        columns = _TrainingColumns(raw, max_cells=8)
        plans = [("trim", "lower"), ("trim",), ("trim", "upper"), ("trim", "lower"),
                 ("trim", "lower", "remove_digits"), (), ("remove_dots",)]
        for plan in plans:
            self.assertEqual(columns.apply(plan), tuple(execute(list(plan), x) for x in raw))
            self.assertLessEqual(len(columns.cache), 2)
        self.assertLess(columns.calls, sum(map(len, plans)) * len(raw))
        other = _TrainingColumns(("  NEW ",), max_cells=0)
        self.assertEqual(other.apply(("trim", "lower")), ("new",))
        self.assertFalse(other.cache)
        self.assertEqual(other.calls, 2)
