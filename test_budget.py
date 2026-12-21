import unittest
from unittest.mock import patch

from budget import evaluate, summarize, validate_record
from evolve import execute
from search import collect
from study import BASE, FAMILIES, SEEDS, trials


class BudgetTests(unittest.TestCase):
    def test_splits_and_feedback(self):
        count = 0
        seen = set()
        for task, seed, _, (train, dev, test) in trials():
            self.assertEqual([len(train), len(dev), len(test)], [18, 18, 200])
            for raw, _ in train + dev + test:
                self.assertNotIn((task, raw), seen)
                seen.add((task, raw))
            count += len(test)

            def proposer(plan, errors, history, seed):
                self.assertTrue(errors)
                self.assertTrue(all((e["raw"], e["want"]) in train for e in errors))
                return ["trim"], {}

            collect(train, dev, BASE, proposer, seed)
        self.assertEqual(count, 10000)

    def test_new_family_targets_reachable(self):
        witnesses = {
            "handle": ["basename", "drop_query", "trim", "remove_digits", "upper"],
            "package": ["trim", "lower", "dash_to_dot", "underscore_to_dot", "collapse_dots"],
            "region": ["drop_domain", "trim", "remove_digits", "remove_dashes", "upper"],
            "route": ["trim", "drop_query", "drop_extension", "lower"],
            "title": ["dash_to_space", "underscore_to_space", "squeeze_spaces", "upper"],
            "document": ["basename", "drop_extension", "remove_dots", "upper"],
        }
        for task, _, _, groups in trials():
            if task in witnesses:
                for split in groups:
                    for raw, want in split:
                        self.assertEqual(execute(witnesses[task], raw), want)

    def test_audit_and_input_identity(self):
        task, seed, digest, (_, dev, _) = next(trials())
        record = dict(task=task, seed=seed, data_sha256=digest,
                      attempts=[dict(plan=BASE, correct=-1, accepted=True)])
        with self.assertRaisesRegex(ValueError, "Validation mismatch"):
            validate_record(record, task, seed, digest, dev)
        with self.assertRaisesRegex(ValueError, "Trial mismatch"):
            validate_record(record, task, seed, "changed", dev)

    def test_evaluation_budgets_and_test_isolation(self):
        task, seed, digest, (train, dev, test) = next(trials())
        attempts = collect(train, dev, BASE, lambda *args: (["trim"], {}), seed)
        record = dict(task=task, seed=seed, data_sha256=digest, model="stub",
                      digest="digest", attempts=attempts)

        def replay(holdout):
            with patch("budget.trials", return_value=[(task, seed, digest, (train, dev, holdout))]):
                return evaluate([record])[0]["runs"]

        with patch("budget.trials", return_value=[(task, seed, digest, (train, dev, test))]):
            with self.assertRaisesRegex(ValueError, "rounds"):
                evaluate([dict(record, attempts=attempts[:1])])
        normal = replay(test)
        changed = replay([(raw, "wrong") for raw, _ in test])
        for key, result in normal.items():
            self.assertEqual(result["selected"], changed[key]["selected"])
            if "_" in key:
                self.assertEqual(result["evaluations"], int(key.split("_")[1]))
        with self.assertRaises(ValueError):
            evaluate([record, dict(record, digest="different")])

    def test_family_pairing(self):
        rows = [dict(task=t, seed=s, runs={
            name: dict(n=200, correct=100 if name.startswith("hybrid") else 50)
            for name in ("fixed", "search_64", "hybrid_64", "search_256", "hybrid_256")
        }) for t in FAMILIES for s in SEEDS]
        result = summarize(rows)
        self.assertEqual(result["n"], 10000)
        self.assertEqual(result["paired"]["64"]["wins"], 50)
        self.assertEqual(result["paired"]["256"]["family_bootstrap_95_pp"], [25, 25])
