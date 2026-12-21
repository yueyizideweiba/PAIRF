"""Check CARLA logs and archive; no running server needed. Optional full command replay."""

import argparse
import csv
import gzip
import json
import tarfile
from pathlib import Path
from collections import defaultdict
import numpy as np
from controller import dt, length, follow
from predict27 import choose


def load(d, group):
    configs = (
        json.loads(
            (
                Path(
                    "grid.json"
                    if group == "trials"
                    else "timing.json"
                    if group == "factor"
                    else group + ".json"
                )
            ).read_text()
        )
        if group != "demo"
        else {}
    )
    if group == "demo":
        for tag in sorted((d / "logs").glob("*.json.gz")):
            name, mode = tag.name.split(".")[0].split("_")
            o = json.load(gzip.open(tag))
            assert o["spec"] == json.loads(Path(name + ".json").read_text())[name]
            yield name, mode, o
        return
    with tarfile.open(d / (group + ".tar")) as tar:
        for path in tar:
            if not path.isfile():
                continue
            name = Path(path.name).parent.name
            mode = Path(path.name).name.split(".")[0]
            o = json.loads(gzip.decompress(tar.extractfile(path).read()))
            assert o["spec"] == configs[name]
            yield name, mode, o


def verify(o, roads, replay):
    data = o["log"]
    spec = o["spec"]
    mode = o["mode"]
    assert len(data) == 201 and len(o["actors"]) == 9
    assert list(o["actors"].values()) == list("ERTABCDFG")
    refs = [roads[k] for k, _, _ in spec["poses"]]
    f = data[0]["frame"]
    events = {}
    for b, i, j, force in o["collisions"]:
        assert f < b <= f + 200 and force > 0
        events.setdefault("".join(sorted([i, j])), round((b - f) * dt, 2))
    hist = []
    last = 0.0
    err = 0.0
    for t, row in enumerate(data):
        assert t == row["step"] and row["frame"] == f + t
        p = np.asarray(row["pos"])
        v = np.asarray(row["v"])
        assert (
            np.max(abs(np.linalg.norm(np.array(row["xyz"])[:, 4:6], axis=1) - v))
            < 1.0e-6
        )
        ab = np.clip((hist[-1][1] - v) / dt, 0.0, 4.0) if hist else np.zeros_like(v)
        hist.append(np.array([p, v, ab]))
        for j, delay in enumerate(spec["delay"]):
            q, u, b = hist[max(0, t - delay)]
            a = follow(q[j] - q[j + 1] - length, spec["gaps"][j], u[j + 1] - u[j], b[j])
            assert abs(a - row["cmd"][j + 1]) < 1e-7
        assert not any(row["cmd"][3:])
        if t % 6 == 0:
            info = row["info"]
            diff = np.asarray(info["N"]) + info["P"] - info["D"]
            err = max(err, np.max(abs(diff)))
            if replay:
                last, y = choose(hist, refs, spec["gaps"], mode)
                for key, value in y.items():
                    assert np.allclose(value, info[key], atol=1e-7, rtol=1e-7), (
                        key,
                        mode,
                        t,
                    )
        if replay:
            assert abs(last - row["cmd"][0]) < 1.0e-7
    return dict(
        contacts=int(bool(events)),
        ego=int(any("E" in k for k in events)),
        pairs=len(events),
        first_seconds=" ".join(k + "@%.2f" % sec for k, sec in events.items()),
        brake=next(
            (round(row["step"] * dt, 2) for row in data if row["cmd"][0] > 0.5), None
        ),
        ego_distance=round(data[-1]["pos"][0] - data[0]["pos"][0], 3),
        max_score_diff=round(err, 9),
    )


def main(d, group, replay):
    roads = dict(np.load("town27.npz"))
    sets = defaultdict(dict)
    out = []
    for name, mode, o in load(d, group):
        assert mode == o["mode"]
        stats = verify(o, roads, replay)
        out.append(dict(scene=name, mode=mode, **stats))
        sets[name][mode] = (o["log"][0]["xyz"], [t["cmd"][0] for t in o["log"]])
    assert len(sets) == dict(demo=3, trials=18, stress=24, timing=8, factor=8)[group]
    for name, s in sets.items():
        np.testing.assert_array_equal(
            np.ptp([q[0] for q in s.values()], axis=0), np.zeros((9, 6))
        )
        if group == "demo":
            assert len(s) == 4 + (name != "left")
        else:
            assert len(s) == dict(trials=4, stress=6, timing=6, factor=2)[group]
    with open(d / (group + ".csv"), "w", newline="") as csvf:
        w = csv.DictWriter(csvf, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(sorted(out, key=lambda r: (r["scene"], r["mode"])))
    print(
        group,
        len(out),
        "runs",
        len(sets),
        "matched initial states",
        "full replay" if replay else "followers checked",
    )
    for mode in sorted(set(r["mode"] for r in out)):
        rows = [r for r in out if r["mode"] == mode]
        ref = (
            "imm_pair"
            if group == "factor"
            else "now_pair"
            if group == "timing"
            else "pair"
            if group == "stress"
            else "full"
        )
        change = sum(s[mode][1] != s[ref][1] for s in sets.values() if mode in s)
        print(
            "  %-7s contacts=%2d ego=%2d pairs=%2d mean ego progress=%.2f m different commands vs %s=%2d"
            % (
                mode,
                *[sum(r[j] for r in rows) for j in ("contacts", "ego", "pairs")],
                np.mean([r["ego_distance"] for r in rows]),
                ref,
                change,
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument(
        "--groups", nargs="+", default=["demo", "trials", "stress", "timing", "factor"]
    )
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    for g in a.groups:
        main(a.root, g, a.replay)
