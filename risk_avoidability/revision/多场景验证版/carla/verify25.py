"""Validate measured observations, timings, selection and all-car sensor evidence from logs."""

from pathlib import Path
from plan25 import decide
from controller import dt, length, follow
import numpy as np
import gzip, sys, json

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
n_states = n_diff = 0
for name in ["queue", "merge", "cross"]:
    records = []
    for mode in ["coast", "noP", "mean"] if name == "cross" else ["noP", "mean"]:
        src = root / "logs" / (name + "_" + mode + ".json.gz")
        if not src.exists():
            raise FileNotFoundError(src)
        o = json.load(gzip.open(src))
        rows = o["log"]
        records.append(o)
        assert len(rows) == 201 and all(
            x["frame"] - rows[0]["frame"] == x["step"] == j for j, x in enumerate(rows)
        )
        assert set(o["actors"].values()) == set("EFRTAB")
        s = o["spec"]
        gaps = [s["g1"], s["g2"]]
        h = []
        hits = {}
        for i, ra, rb, f in o["collisions"]:
            assert f > 0
            hits.setdefault(
                "".join(sorted((ra, rb))), round((i - rows[0]["frame"]) * 0.05, 2)
            )
        for i, x in enumerate(rows):
            own = np.array(x["x"][:4])
            v = np.array(x["v"][:4])
            b = (
                np.maximum(0, np.minimum(4.0, (h[-1][1] - v) / dt))
                if h
                else np.zeros(4)
            )
            h.append(np.array([own, v, b]))
            if i % 6 == 0:
                if mode == "coast":
                    b0 = 0.0
                else:
                    b0, d = decide(h, gaps, mode, (x["y"][1], x["vy"][1]))
                    for field in ("F", "P", "N", "k", "r"):
                        assert np.allclose(
                            d[field], x["info"][field], atol=1.0e-7, rtol=0.0
                        )
                    n_states += 1
                    n_diff += np.count_nonzero(
                        abs(np.array(d["direct"]) - np.array(d["N"]) - np.array(d["P"]))
                        > 1.0e-8
                    )
                    assert len(d["F"]) == 22
                    assert d["F"][d["k"]] <= d["F"][d["r"]] + 1.0e-7
            assert abs(b0 - x["cmd"][0]) < 1.0e-9
            for j, lag in enumerate([s["d1"], s["d2"]]):
                a = [0, 2][j]
                b = [2, 3][j]
                p, w, t = h[max(0, i - lag)]
                assert (
                    abs(
                        follow(p[a] - p[b] - length, gaps[j], w[b] - w[a], t[a])
                        - x["cmd"][b]
                    )
                    < 1e-6
                )
        assert rows[0]["xyz"] == records[0]["log"][0]["xyz"]
        first = [
            next((r["step"] / 20 for r in rows if r["cmd"][j] > 0.5), None)
            for j in range(4)
        ]
        print(
            name,
            mode,
            "events",
            hits,
            "minRT",
            round(min(z["x"][2] - z["x"][3] - length for z in rows), 3),
            "brakeEFRT",
            first,
        )
    a, b = records[0], records[-1]
    kk = a["collisions"][0][0] - a["log"][0]["frame"]
    assert a["collisions"] and not b["collisions"]
    if name == "cross":
        assert np.allclose(
            [x["cmd"][0] for x in records[1]["log"]], [x["cmd"][0] for x in b["log"]]
        )
    else:
        for i in range(201):
            assert a["log"][i]["xyz"][1] == b["log"][i]["xyz"][1]
    t = b["log"][kk]
    print(
        "by first contact",
        round(kk * 0.05, 2),
        "RT",
        round(t["x"][2] - t["x"][3] - length, 3),
    )

print(
    "Direct vs N+P, number of evaluated states",
    n_states,
    "of candidates",
    n_states * 22,
    "differing candidates",
    n_diff,
)
