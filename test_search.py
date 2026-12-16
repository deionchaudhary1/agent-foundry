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
