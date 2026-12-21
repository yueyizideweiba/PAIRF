"""Prespecified perturbations around the three displayed configurations."""

from pathlib import Path
import json


def run():
    configs = {}
    for k in ["left", "fork", "weave"]:
        base = json.loads(Path(k + ".json").read_text())[k]
        for d in (-1.5, 0.0, 1.5):
            for i, delay in enumerate(([8, 16], [12, 24])):
                s = json.loads(json.dumps(base))
                s["delay"] = delay
                for j in [3, 4] if k != "fork" else [3]:
                    s["poses"][j][1] += d
                configs["%s%+.1f_%d" % (k, d, i)] = s
    return configs


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
