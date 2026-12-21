"""Additional time-of-arrival stress test. Not an independent road sample."""

from pathlib import Path
import json


def stress():
    configs = {}
    for case in ["left", "fork", "weave"]:
        for off in [-9, -6, -4, -2, 0, 3, 6, 9]:
            src = json.loads(Path(case + ".json").read_text())[case]
            for j in [3, 4] if case != "fork" else [3]:
                src["poses"][j][1] += off
            configs[case + "%+d" % off] = src
    return configs


if __name__ == "__main__":
    print(json.dumps(stress(), indent=2))
