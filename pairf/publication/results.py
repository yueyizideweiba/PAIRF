"""Read manuscript counts while keeping archived CARLA outcomes intact."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
METRICS = ("contact", "done", "short", "ego", "neighbor", "strong_brake", "lateral")


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def results():
    logs = rows(HERE.parent / "analysis/isolation.csv")
    (correction,) = rows(HERE / "pairf_A.csv")
    if (correction["group"], correction["method"], int(correction["n"])) != (
        "A",
        "lean",
        96,
    ):
        raise ValueError("Expected the A-group PAIRF aggregate")
    table = {}
    for label, scope in [("A", "all"), ("B", "fresh")]:
        keys = None
        for method in ("one_responding", "lean"):
            records = [r for r in logs if r["scope"] == scope and r["method"] == method]
            ids = {(r["batch"], r["family"], r["scene"]) for r in records}
            if (
                len(records) != 96
                or len(ids) != 96
                or (keys is not None and keys != ids)
            ):
                raise ValueError("Incomplete archived cohort")
            keys = ids
            if label == "A" and method == "lean":
                records = [correction]
            counts = tuple(sum(int(r[c]) for r in records) for c in METRICS)
            if sum(counts[:3]) != 96 or not max(counts[3:5]) <= counts[0] <= sum(
                counts[3:5]
            ):
                raise ValueError("Inconsistent contact counts")
            table[label, method] = counts
    return table


def report():
    print("Manuscript counts | group A PAIRF supplied as totals only")
    print("group policy", *METRICS)
    for key, counts in results().items():
        print(*key, *counts)


if __name__ == "__main__":
    report()
