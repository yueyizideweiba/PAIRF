"""Cache road axes by arc length, measured from entry into the junction.
Only public CARLA OpenDRIVE waypoint geometry is used by the controller."""

import numpy as np
from pathlib import Path
import sys
from collections import defaultdict

# For each approach, list the road/lane immediately before and after the junction.
cross = {
    "curve": ("20/4", "338/1", "14/1 933/1 13/1"),  # from east to south
    "car": ("18/-1 19/-1", "255/-1", "20/-1 875/-1 21/-1"),
    "outer": ("18/-2 19/-2", "255/-2", "20/-2 875/-2 21/-2"),
    "corner": ("13/-2 934/-2 14/-2", "344/-1", "20/-2 875/-2 21/-2"),
    "opp": ("22/-2 16/2 15/2", "286/1", "19/5 18/5 832/1 6/-1"),
    "inbound": ("20/5", "395/1", "15/-2 16/-2 22/2 41/1 7/-2 17/2"),
    "tright": ("20/-2 875/-2 21/-2", "579/-1", "2/2 676/2 1/2"),
    "cut": ("13/-1 934/-1 14/-1", "256/-1", "19/4 18/4 787/1 5/1"),
    "bturn": ("1/-1 675/-1 2/-1", "584/-1", "21/5 876/5 20/5"),
    "bsouth": ("10/1 0/1 3/1", "565/1", "2/1 676/1 1/1"),
    "bouter": ("10/2 0/2 3/2", "565/2", "2/2 676/2 1/2"),
    "bnorth": ("1/-2 675/-2 2/-2", "566/-2", "3/-2 0/-2 10/-2"),
    "hwest": ("10/-1 17/-1 7/1", "24/1", "22/-1 16/1 15/1 466/1 14/1"),
    "hmerge": ("15/-2 16/-2 22/2", "41/1", "7/-2 17/2 10/2"),
    "hcross": ("6/-1", "89/-1", "7/-1 17/1 10/1"),
    "houter": ("6/-2", "89/-2", "7/-2 17/2 10/2"),
    "hright": ("6/-2", "125/-1", "22/-2 16/2 15/2 466/2"),
    "hpass": ("10/-2 17/-2 7/2", "90/2", "6/2"),
    "hexit": ("15/-1 16/-1 22/1", "105/1", "6/1"),
}


def cache(m):
    ws = defaultdict(list)
    for v in m.generate_waypoints(0.12):
        q = v.transform
        ws["%d/%d" % (v.road_id, v.lane_id)].append(
            (v.s * np.sign(-v.lane_id), q.location.x, q.location.y)
        )
    roads = {}
    for nm, ops in cross.items():
        raw = np.array([i[1:] for op in ops for k in op.split() for i in sorted(ws[k])])
        ns = len([1 for k in ops[0].split() for i in ws[k]])
        ds = np.linalg.norm(np.diff(raw, axis=0), axis=1)
        s = np.r_[0, ds.cumsum()] - ds[:ns].sum()
        if ds.max() > 0.65:
            print(
                nm, "check discontinuity", ds.max(), raw[ds.argmax() : ds.argmax() + 2]
            )
        assert ds.max() < 0.65
        x, y = np.stack([np.interp(U, s, z) for z in raw.T])
        for i in [0, -1]:
            idx = s[i]
            t = np.sign(i + 0.5) * (U - idx) < 0
            theta = np.arctan2(
                *((raw[i] - raw[5 if i == 0 else -6]) * (-1 if i == 0 else 1))[::-1]
            )
            x[t] = raw[i, 0] + (U[t] - idx) * np.cos(theta)
            y[t] = raw[i, 1] + (U[t] - idx) * np.sin(theta)
        h = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
        roads[nm] = np.stack((x, y, h), axis=-1)
    return roads


U = np.linspace(-160, 220, 3801)


def axis(a, s):
    j = np.clip(10 * s + 1600, 0, len(a) - 1.000001)
    i = np.int32(j)
    w = np.asarray(j - i)[..., None]
    return a[i] + w * (a[i + 1] - a[i])


def coord(a, x, y):
    d = np.square(a[:, :2] - [x, y]).sum(1)
    i = d.argmin()
    dx, dy = [x, y] - a[i, :2]
    q = a[i, 2]
    return U[i] + dx * np.cos(q) + dy * np.sin(q), dy * np.cos(q) - dx * np.sin(q)


if __name__ == "__main__":
    import carla

    p = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else "/opt/carla/CarlaUE4/Content/Carla/Maps/OpenDrive/Town10HD_Opt.xodr"
    )
    m = carla.Map("Town10HD_Opt", p.read_text())
    roads = cache(m)
    np.savez_compressed("town27.npz", **roads)
    for k, v in roads.items():
        print(
            k,
            " ".join(
                "%.1f,%.1f/%d" % (x, y, np.rad2deg(h))
                for x, y, h in axis(v, np.arange(-40, 61, 10))
            ),
        )
