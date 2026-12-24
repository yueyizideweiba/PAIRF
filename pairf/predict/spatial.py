"""From risk_avoidability, recompute the two spatial panels and the timing example."""

from pathlib import Path
import sys
import numpy as np
from PIL import Image
from ranking import (
    raw,
    geometry,
    sh,
    encode,
    predict,
    dims,
    softmax,
    expit,
    state,
    m,
    inputs,
    scores,
    official,
    stabilize,
)
from experiments.solver.path_contact import ref
import experiments.solver.comparison as cm


def main(outd):
    outd.mkdir(exist_ok=True, parents=True)
    stabilize(save_diff=False)
    for ds, rec, e, f in [
        ("inD", 15, 97, 6736),
        ("rounD", 21, 556, 21269),
        ("rounD", 21, 556, 21205),
    ]:
        df, cl, sc = raw(ds, rec)
        a = df.to_numpy()
        ii, ff = [df.index.get_level_values(k).values for k in [0, 1]]
        j = df.index.get_loc((e, f))
        ix = np.flatnonzero(ff == f)
        ix = ix[np.argsort(np.linalg.norm(a[ix, :2] - a[j, :2], axis=1))]
        i = ix[1:6]
        print(ds, rec, e, f)
        x, b, R, pos, v, social, direction = encode(ds, rec, a, ii, ff, i)
        area = geometry(ds, rec)[0]
        sh.prepare(area)
        _, xy, d, l, u, ok, p = predict(
            dict(
                x=x,
                m=b,
                R=R,
                pos=pos,
                v=v.astype("f"),
                social=social.astype("f"),
                direction=direction.astype("f"),
            ),
            area,
            "axis",
            37,
        )
        gate = (
            (v > 0.5)
            & ~cl.loc[ii[i]].isin(dims).to_numpy()
            & sh.intersects_xy(area, *pos.T)
        )
        p[~gate, :-1] = (softmax(l, axis=1) * (1 - expit(u[:, None])))[~gate]
        cv = (R[:, None, None] * (d[..., None, :] / 1.644854) ** 2) @ R[
            :, None, None
        ].swapaxes(-1, -2)
        pr = list(zip(xy, cv[..., [0, 0, 1], [0, 1, 1]], p))
        st = a[np.r_[j, i]].copy()
        for k in np.flatnonzero((st[:, 3:5] <= 0).any(1)):
            st[k, 3:5] = dims[cl.loc[ii[np.r_[j, i][k]]]]
        ego, *os1 = state(st)
        es = [ego] * 5
        center = ego.position
        gt = a[i[:, None] + np.arange(1, 76), :3]
        assert np.all(ii[i + 75] == ii[i])
        parts = list(zip(es, os1, pr, gt, ii[i]))
        pose = m.poses([ego])
        s, R = inputs(es, os1, pr)
        s = s[:, :1]

        bg = np.array(
            Image.open(
                Path("highD_inD_exiD_rounD")
                / (ds + "-dataset")
                / "data"
                / f"{rec:02d}_background.png"
            ).convert("RGB")
        )
        ax = np.arange(-35, 36) * 0.4
        pts = np.stack(np.meshgrid(ax, ax), -1).reshape(-1, 2) + center
        U = R[0, :, 0]
        L = U * st[0, 4] / 2
        w = R[0, :, 1] * st[0, 3] / 2
        off = pose[0][0, 0, 0, -1] - center
        mask = sh.covers(
            area,
            sh.polygons(
                pts[:, None, :] + np.array([-L + w, L + off + w, L + off - w, -L - w])
            ),
        )
        for o in os1:
            h = o.yaw
            F = np.array([np.sin(h), np.cos(h)]) * o.dimensions[2] / 2
            B = np.array([np.cos(h), -np.sin(h)]) * o.dimensions[0] / 2
            norm = np.array(
                [U, R[0, :, 1], [np.sin(h), np.cos(h)], [np.cos(h), -np.sin(h)]]
            )
            mask &= (
                abs((pts - o.position) @ norm.T)
                > (abs(norm @ L) + abs(norm @ w) + abs(norm @ F) + abs(norm @ B))
            ).any(-1)
        c, h = np.rint(pts / [sc, -sc]).astype(int).T
        mask &= bg[h, c].max(-1) > 12
        pts = np.vstack([center, pts[mask]]) if f != 21205 else center[None]
        grid = (pts - center) @ R[0]
        hit = np.zeros(len(grid), bool)
        for k, o in enumerate(os1):
            hj = gt[k, :, 2]
            A = np.stack([np.sin(hj), np.cos(hj)], 1)
            B = np.stack([np.cos(hj), -np.sin(hj)], 1)
            dx = gt[k, :, :2][None] - pose[0][0, 0, 0][None] - (pts - center)[:, None]
            y = np.ones(dx.shape[:2], bool)
            for N in [U, R[0, :, 1], A, B]:
                y &= (
                    abs((dx * N).sum(-1))
                    <= abs(N @ L)
                    + abs(N @ w)
                    + abs((A * N).sum(-1)) * o.dimensions[2] / 2
                    + abs((B * N).sum(-1)) * o.dimensions[0] / 2
                )
            hit |= y.any(1)
        assert (len(hit) - 1, int(hit[1:].sum())) == {
            6736: (571, 389),
            21269: (177, 109),
            21205: (0, 0),
        }[f]
        print("grid", len(hit) - 1, hit[1:].sum(), hit[0], flush=True)
        glr = 1 - (1 - scores(es, os1, pr, "conditional", grid, hold=True)[:, 0]).prod(
            0
        )
        print("glr", glr[0], flush=True)
        tum = official(parts, grid, curves=True)
        print("tum", tum[0].max(), flush=True)
        pk, ac = np.array(
            [1 - (1 - np.array(ref(s, g))[:, :, 0]).prod(1) for g in grid]
        ).transpose(1, 0, 2)
        res = np.column_stack([glr, tum.max(1), pk.max(1), ac[:, -1]])
        print("res", res[0], flush=True)
        print(
            "errors",
            ((res[1:] <= 0.5) & hit[1:, None]).sum(0),
            ((res[1:] > 0.5) & ~hit[1:, None]).sum(0),
            flush=True,
        )
        np.savez(
            outd / f"{f}.npz",
            st=st,
            ids=ii[np.r_[j, i]],
            sc=sc,
            pts=pts,
            hit=hit,
            res=res,
            tum=tum,
            pk=pk,
            ac=ac,
            s=s,
            grid=grid,
            R=R[0],
            gt=gt,
            glrin=cm.prepare(
                es, os1, pr, 1.5 * (np.polynomial.legendre.leggauss(24)[0] + 1), True
            )[:1][0],
            disp=cm.prepare(
                es, os1, pr, 1.5 * (np.polynomial.legendre.leggauss(24)[0] + 1), True
            )[1],
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
