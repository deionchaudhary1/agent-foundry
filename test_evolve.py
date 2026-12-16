import unittest
from evolve import execute, experiment, improve, score, tasks, repair


class TestLoop(unittest.TestCase):
    def test_no_regressions(self):
        data = [("AA", "AA"), ("Bb", "bb"), ("Cc", "cc")]
        self.assertFalse(improve(score([], data), score(["lower"], data)))

    def test_selection(self):
        train, dev, test = tasks(42)
        self.assertFalse(set(train) & set(test))
        plans = iter(
            [
                ["lower", "trim", "drop_tag", "drop_domain", "underscore_to_dot"],
                ["upper"],
            ]
        )

        def propose(plan, errors, prior, seed):
            self.assertTrue(all((e["raw"], e["want"]) in train for e in errors))
            return next(plans), {}

        r = experiment(42, 2, propose)
        self.assertEqual([a["accepted"] for a in r["attempts"]], [True, False])
        self.assertEqual(r["selected"], r["attempts"][0]["candidate"])

    def test_bad_tool(self):
        with self.assertRaises(ValueError):
            execute(["shell"], "x")

    def test_repair(self):
        plan = repair(["lower"], ["remove_digits", "lower", "trim"], [(" A2 ", "a2")])
        self.assertEqual(execute(plan, " B3 "), "b3")
