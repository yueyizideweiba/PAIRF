"""Keep an audit trail of exploratory searches without mixing them into the fixed series."""

import sys
import gzip
import json
import csv
from pathlib import Path


def write(root):
    with Path("exploration.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "round",
                "scene",
                "mode",
                "first_contact_s",
                "all_pairs",
                "initial_configuration",
            ]
        )
        for folder in ("probe", "grid1", "grid2", "grid3", "grid4", "grid5"):
            for f in sorted((root / folder).glob("*/*.json.gz")):
                o = json.load(gzip.open(f))
                c = o["collisions"]
                w.writerow(
                    [
                        folder,
                        f.parent.name,
                        o["mode"],
                        round((c[0][0] - o["log"][0]["frame"]) * 0.05, 2) if c else "",
                        " ".join(sorted(set("".join(sorted(v[1:3])) for v in c))),
                        json.dumps(o["spec"], separators=(",", ":")),
                    ]
                )


if __name__ == "__main__":
    write(Path(sys.argv[1]))
