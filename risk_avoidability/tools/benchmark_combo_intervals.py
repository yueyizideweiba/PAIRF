"""Controlled deterministic combo benchmark. Recheck every reported optimum by simulation."""
from pathlib import Path
import sys, csv, itertools
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import phase_zones as p
from dggt.studio.backend import combo_intervals as ci

OUT = ROOT / "runs/replay_comparison"


def scene(speed, gap, other_speed):
    pa = np.eye(4)
    pb = np.eye(4)
    pb[2, 3] = gap + 4.5
    z = np.zeros(3)
    dims = [1.8, 1.6, 4.5]
    return (
        pa,
        np.array([0.0, 0.0, speed]),
        z,
        dims,
        pb,
        np.array([0.0, 0.0, other_speed]),
        z,
        dims,
    )


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for speed, gap, other in itertools.product(
        (10.0, 14.0, 18.0), (7.0, 11.0, 15.0, 19.0, 23.0), (0.0, 4.0)
    ):
        args = scene(speed, gap, other)
        cfg = dict(
            p.PHASE_PARAMS_DEFAULT,
            dt_pred_s=0.2,
            horizon_s=3.0,
            t_reaction_s=0.7,
            capability_model="ellipse",
            cap_brake_mps2=7.75,
            cap_lat_mps2=7.75,
            lateral_profile="const_accel",
        )
        sections = ci.contact_sections(
            *args, cfg, 7.75, None, p._advance, p._advance_other
        )
        for a in np.linspace(0.019, 7.749, 35):
            expected = next(t for l, r, t in sections if l <= a <= r)
            assert expected == p._brake_contact_time(*args, a, cfg), (a, expected, args)
        row = dict(speed=speed, gap=gap, other_speed=other)
        for key, fracs in [("six", p.COMBO_BRAKE_FRACS), ("interval", None)]:
            lvl, res = p._combo_tier(*args, cfg, 2.0, 7.75, 3.0, 2.0, 0.7, fracs=fracs)
            row[key] = lvl
            row[key + "_cost"] = res["a_x_mps2"] + res["a_lat_mps2"] if res else None
        rows.append(row)
    with (OUT / "combo_benchmark.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
