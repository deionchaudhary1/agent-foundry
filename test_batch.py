import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from batch import audit_csv, audit_files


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

    def test_shared_namespace_and_source_provenance(self):
        other = self.folder / "private-name.csv"
        self.source.write_text('id,note\nA,"multi\nline"\nB,first\nC,local\nc,local\n')
        other.write_text("id,note\nB,second\n ,missing\na,last\n")
        plan = self.folder / "plan.json"
        plan.write_text(json.dumps({"selected": self.plan}))
        result = subprocess.run([sys.executable, str(Path(__file__).with_name("fit.py")),
                                 "batch", plan, self.source, other, "--column", "id", "--out", self.out],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(json.loads(result.stdout), dict(rows=7, ready=2, review=5, blank=1,
                         sources=2, collision_groups=2, cross_file_groups=1, collision_rows=4))
        self.assertNotIn(other.name, result.stdout)
        with (self.out / "review.csv").open(newline="") as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual([(r["foundry_source"], r["foundry_record"]) for r in records],
                         [("1","1"), ("1","3"), ("1","4"), ("2","2"), ("2","3")])
        self.assertEqual(records[0]["note"], "multi\nline")
        self.assertEqual(records[-1]["foundry_status"], "collision")

    def test_invalid_last_shard_prevents_any_publication(self):
        self.source.write_text("id,name\nA,one\n")
        other = self.folder / "last.csv"
        for content in ["name,id\ntwo,B", "id,name\n", "id,name\nB", "id,foundry_source\nB,2"]:
            other.write_text(content)
            with self.assertRaises(ValueError):
                audit_files(self.plan, [self.source, other], "id", self.out)
            self.assertFalse(self.out.exists())
        with self.assertRaises(ValueError):
            audit_files(self.plan, [], "id")

    def test_late_collision(self):
        with self.source.open("w") as f:
            f.write("id\n")
            for i in range(100_000):
                f.write(f"A{i}\n")
            f.write("a0\n")
        summary = audit_csv(self.plan, self.source, "id")
        self.assertEqual((summary["collision_rows"], summary["ready"]), (2, 99999))
