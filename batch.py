"""Apply an audited workflow to an identifier column without silently merging IDs."""

from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from evolve import execute, validate

EXTRA = ["foundry_record", "foundry_value", "foundry_status"]


def ingest(db, plan, source, column, export):
    db.execute("CREATE TABLE rows(id INTEGER PRIMARY KEY, data TEXT, value TEXT)")
    db.execute("CREATE TABLE groups_by_value(value TEXT PRIMARY KEY, first_raw TEXT, mixed INTEGER)")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if not header or len(set(header)) != len(header) or any(not h.strip() for h in header):
            raise ValueError("Expected unique, nonempty CSV headers")
        if column not in header or set(header).intersection(EXTRA):
            raise ValueError("Missing identifier column or reserved foundry header")
        index = header.index(column)
        for number, row in enumerate(reader, 1):
            if len(row) != len(header):
                raise ValueError(f"Wrong field count at data record {number}")
            raw = row[index]
            value = execute(plan, raw)
            if not value.strip():
                value = None
            else:
                # Once two distinct inputs coincide, every row in this group needs review.
                db.execute("""
                    INSERT INTO groups_by_value VALUES (?, ?, 0)
                    ON CONFLICT(value) DO UPDATE SET mixed = 1
                    WHERE first_raw <> excluded.first_raw
                """, (value, raw))
            data = json.dumps(row, ensure_ascii=False) if export else None
            db.execute("INSERT INTO rows VALUES (?, ?, ?)", (number, data, value))
    return header


def export_rows(db, header, folder, out, summary):
    with (folder / "ready.csv").open("x", newline="", encoding="utf-8") as ready, \
         (folder / "review.csv").open("x", newline="", encoding="utf-8") as review:
        writers = [csv.writer(ready), csv.writer(review)]
        for writer in writers:
            writer.writerow(header + EXTRA)
        for number, data, value, mixed in db.execute("""
            SELECT id, data, rows.value, mixed FROM rows
            LEFT JOIN groups_by_value USING(value) ORDER BY id
        """):
            status = "blank" if value is None else "collision" if mixed else "ready"
            writers[status != "ready"].writerow(json.loads(data) + [number, value, status])
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    # Reserve a fresh directory only after parsing, classification and writing succeed.
    out.mkdir(mode=0o700)
    for name in ("review.csv", "ready.csv", "summary.json"):
        (folder / name).rename(out / name)


def audit_csv(plan, source, column, out=None):
    validate(plan)
    with TemporaryDirectory(dir=out.parent if out else None) as temp:
        folder = Path(temp)
        with closing(sqlite3.connect(folder / "batch.sqlite")) as db:
            header = ingest(db, plan, source, column, out is not None)
            total, blank, collisions = db.execute("""
                SELECT count(*), count(*) - count(rows.value), coalesce(sum(mixed), 0)
                FROM rows LEFT JOIN groups_by_value USING(value)
            """).fetchone()
            if not total:
                raise ValueError("Expected at least one CSV data record")
            groups = db.execute("SELECT count(*) FROM groups_by_value WHERE mixed = 1").fetchone()[0]
            summary = dict(rows=total, ready=total-blank-collisions, review=blank+collisions,
                           blank=blank, collision_rows=collisions, collision_groups=groups)
            if out is not None:
                export_rows(db, header, folder, out, summary)
            return summary
