import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evolve import score
from zones import ROOT, collect_pair, replay, trials


class ZoneTests(unittest.TestCase):
    def test_holdout_and_solutions(self):
        solutions = {
            "label": ["basename", "lower", "underscore_to_space", "dash_to_space"],
            "compact": ["basename", "upper", "remove_underscores", "remove_dashes"],
            "slug": ["basename", "lower", "underscore_to_space", "space_to_dash"],
        }
        holdout = None
        for task, _, _, groups in trials():
            train, dev, test = [{z for z, _ in split} for split in groups]
            self.assertEqual((len(train), len(dev), len(test)), (18, 18, 300))
            self.assertEqual(len(train | dev | test), 336)
            self.assertTrue(all(z.count("/") == 1 for z in train | dev))
            if holdout is None:
                holdout = test
            self.assertEqual(test, holdout)
            for split in groups:
                self.assertFalse(score(solutions[task], split)["failures"])

    def test_existing_directory_is_safe(self):
        with TemporaryDirectory() as folder:
            with self.assertRaises(FileExistsError):
                collect_pair(Path(folder))

    def test_swapped_models_and_changed_decisions_fail(self):
        original = (ROOT / "zone-study/llama3.1.jsonl").read_text().splitlines()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "llama3.1.jsonl"
            row = json.loads(original[0])
            row["model"] = "other"
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Unexpected model"):
                replay(path.parent)
            row = json.loads(original[0])
            attempt = row["attempts"][0]
            attempt["accepted"] = not attempt["accepted"]
            path.write_text("\n".join([json.dumps(row)] + original[1:]))
            with self.assertRaisesRegex(ValueError, "Validation mismatch"):
                replay(path.parent)
