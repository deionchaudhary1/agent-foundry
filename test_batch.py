import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from batch import audit_csv


class BatchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.source = self.folder / "source.csv"
        self.out = self.folder / "new"
        self.plan = ["trim", "lower"]

    def test_review_every_member_and_preserve_records(self):
        self.source.write_text('\ufeffid,note\nA,"first, row"\nB,"multi\nline"\nB,3\n ,4\na,5\nA,6\n')
        before = self.source.read_bytes()
        summary = audit_csv(self.plan, self.source, "id", self.out)
        self.assertEqual(summary, dict(rows=6, ready=2, review=4, blank=1,
                                       collision_groups=1, collision_rows=3))
        self.assertEqual(summary, json.loads((self.out / "summary.json").read_text()))
        with (self.out / "ready.csv").open(newline="") as f:
            ready = list(csv.DictReader(f))
        with (self.out / "review.csv").open(newline="") as f:
            review = list(csv.DictReader(f))
        self.assertEqual([r["foundry_record"] for r in ready], ["2", "3"])
        self.assertEqual(ready[0]["note"], "multi\nline")
        self.assertEqual([r["foundry_status"] for r in review],
                         ["collision", "blank", "collision", "collision"])
        self.assertEqual(review[0]["note"], "first, row")
        with self.assertRaises(FileExistsError):
            audit_csv(self.plan, self.source, "id", self.out)
        self.assertEqual(before, self.source.read_bytes())

    def test_invalid_records_do_not_leave_exports(self):
        for content in ["id\n", "id,id\na,b", "other\na", "id,foundry_value\na,b",
                        'id\n"unclosed', "id\na\nb,c", "id,other\na"]:
            with self.subTest(content=content):
                self.source.write_text(content)
                with self.assertRaises((ValueError, csv.Error)):
                    audit_csv(self.plan, self.source, "id", self.out)
                self.assertFalse(self.out.exists())

    def test_cli_exit_codes_and_private_preview(self):
        workflow = self.folder / "plan.json"
        workflow.write_text(json.dumps({"selected": self.plan}))
        for inputs, expected in [("Sensitive\nSENSITIVE", 1), ("Sensitive\nOther", 0), ("bad,row", 2)]:
            self.source.write_text("id\n" + inputs)
            run = subprocess.run([sys.executable, str(Path(__file__).with_name("fit.py")),
                                  "batch", workflow, self.source, "--column", "id"],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, expected, run.stderr)
            if expected < 2:
                self.assertEqual(json.loads(run.stdout)["rows"], 2)
            self.assertNotIn("sensitive", run.stdout.lower())
            self.assertEqual(len(list(self.folder.iterdir())), 2)

    def test_late_collision(self):
        with self.source.open("w") as f:
            f.write("id\n")
            for i in range(100_000):
                f.write(f"A{i}\n")
            f.write("a0\n")
        summary = audit_csv(self.plan, self.source, "id")
        self.assertEqual((summary["collision_rows"], summary["ready"]), (2, 99999))
