"""Offline OpenDRIVE centroid check, CARLA library required, no live server."""

import carla
import argparse
import gzip
import tarfile
import json
from pathlib import Path


def rawlogs(d, group):
    if group == "demo":
        for p in sorted((d / "logs").glob("*.json.gz")):
            yield p.name, json.load(gzip.open(p))
    else:
        with tarfile.open(d / (group + ".tar")) as tar:
            for p in tar:
                if p.isfile():
                    yield p.name, json.loads(gzip.decompress(tar.extractfile(p).read()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument(
        "--xodr",
        type=Path,
        default=Path(
            "/opt/carla/CarlaUE4/Content/Carla/Maps/OpenDrive/Town10HD_Opt.xodr"
        ),
    )
    p.add_argument(
        "--groups", nargs="+", default=["demo", "trials", "stress", "timing", "factor"]
    )
    a = p.parse_args()
    m = carla.Map("Town10HD_Opt", a.xodr.read_text())
    cache = {}
    for group in a.groups:
        total = bad = 0
        for name, o in rawlogs(a.root, group):
            stop = min([a[0] for a in o["collisions"]] + [10**12])
            for t in o["log"]:
                if t["frame"] > stop:
                    break
                for i, (x, y, z, *_) in enumerate(t["xyz"]):
                    key = (x, y, z)
                    if key not in cache:
                        cache[key] = (
                            m.get_waypoint(carla.Location(*key), project_to_road=False)
                            is not None
                        )
                    total += 1
                    if not cache[key]:
                        bad += 1
                        if bad <= 4:
                            print(name, i, t["step"], key)
        print(
            group,
            "vehicle centroids through first contact",
            total,
            "outside driving lane",
            bad,
        )
