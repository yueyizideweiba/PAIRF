"""Read all grid runs without unpacking. Compute paired event changes and check guards."""

from pathlib import Path
from collections import Counter
import sys, csv, json, tarfile, gzip, numpy as np
from controller import length

root = Path(__file__).resolve().parent
out = Path(sys.argv[2]) if len(sys.argv) > 2 else root
out.mkdir(exist_ok=True, parents=True)
specs = json.loads((root / "grid.json").read_text())
modes = ("ego", "noP", "mean", "direct")
audit = Counter()
summary = []


def read(tar, key, mode):
    stream = tar.extractfile(f"grid/{key}/{mode}.json.gz")
    row = json.loads(gzip.decompress(stream.read()))
    assert row["spec"] == specs[key] and row["mode"] == mode
    assert len(row["log"]) == 201 and len(row["actors"]) == 6
    assert all(
        x["step"] == j and x["frame"] == j + row["log"][0]["frame"]
        for j, x in enumerate(row["log"])
    )
    for x in row["log"][::6]:
        d = x["info"]
        assert d["F"][d["k"]] <= d["F"][d["r"]] + 1.0e-8
        audit["states"] += 1
        audit[key.rstrip("0123456789")] += int(
            np.count_nonzero(abs(np.asarray(d["direct"]) - d["N"] - d["P"]) > 1.0e-8)
        )
        audit["candidate_diff"] += int(
            np.count_nonzero(abs(np.asarray(d["direct"]) - d["N"] - d["P"]) > 1.0e-8)
        )
    return row


with tarfile.open(Path(sys.argv[1]) if len(sys.argv) > 1 else root / "grid.tar") as t:
    for key, spec in specs.items():
        a = {m: read(t, key, m) for m in modes}
        for m, o in a.items():
            assert o["log"][0]["xyz"] == a["ego"]["log"][0]["xyz"]
            for x, y in zip(o["log"], a["ego"]["log"]):
                assert x["cmd"][1] == y["cmd"][1] and x["steer1"] == y["steer1"]
            audit["pairs"] += 1
        log = {m: np.asarray([r["cmd"][0] for r in o["log"]]) for m, o in a.items()}
        item = {"key": key, **spec}
        audit["candidate_changed"] += int(
            any(
                x["info"]["k"] != y["info"]["k"]
                for x, y in zip(a["direct"]["log"][::6], a["mean"]["log"][::6])
            )
        )
        audit["ego_vs_noP"] += int(
            not np.allclose(log["ego"], log["noP"], atol=1.0e-8, rtol=0)
        )
        assert not any(x["info"]["k"] != x["info"]["r"] for x in a["ego"]["log"][::6])
        for m, o in a.items():
            ev = {"".join(sorted((i, j))) for _, i, j, f in o["collisions"] if f > 0}
            item[m + "_pairs"] = " ".join(sorted(ev))
            item[m + "_ego"] = int(any("E" in p for p in ev))
            item[m + "_background"] = int(any("E" not in p for p in ev))
            item[m + "_min_RT"] = round(
                min(x["x"][2] - x["x"][3] - length for x in o["log"]), 4
            )
            item[m + "_different_control"] = int(
                not np.allclose(log["mean"], log[m], atol=1.0e-8, rtol=0)
            )
        summary.append(item)
with (out / "grid.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
for family in ("queue", "merge", "cross", "all"):
    rr = [r for r in summary if family in [r["case"], "all"]]
    print(family, len(rr))
    for mode in modes:
        key = mode + "_background"
        print(
            mode,
            "ego",
            sum(r[mode + "_ego"] for r in rr),
            "background",
            sum(r[key] for r in rr),
            "prevented",
            sum(r[key] > r["mean_background"] for r in rr),
            "introduced",
            sum(r[key] < r["mean_background"] for r in rr),
            "changed controls",
            sum(r[mode + "_different_control"] for r in rr),
        )
print(
    "trajectories",
    audit["pairs"],
    "states",
    audit["states"],
    "candidates differing between direct and N+P",
    audit["candidate_diff"],
)

print("Nonidentical candidates", dict(audit))
