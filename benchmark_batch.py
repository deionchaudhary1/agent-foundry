"""Reproduce the last-row collision check on one million synthetic identifiers."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from batch import audit_csv


def main():
    with TemporaryDirectory() as folder:
        source = Path(folder) / "ids.csv"
        with source.open("w", encoding="utf-8") as f:
            f.write("id\n")
            for i in range(999_999):
                f.write(f"Product_{i:07}\n")
            f.write("product.0000000\n")
        start = perf_counter()
        result = audit_csv(["underscore_to_dot", "trim", "lower"], source, "id")
        elapsed = perf_counter() - start
        if result != dict(rows=1_000_000, ready=999_998, review=2, blank=0,
                          collision_rows=2, collision_groups=1):
            raise RuntimeError(result)
        print(result, f"{elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
