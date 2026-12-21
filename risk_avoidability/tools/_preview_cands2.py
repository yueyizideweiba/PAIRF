#!/usr/bin/env python
"""候选案例速览 v2：带分位数色带，只用来挑案例。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402
from PIL import Image  # noqa: E402

from experiments import dataset_registry as REG  # noqa: E402
from experiments.viz import background as BG  # noqa: E402
from tools.plot_qtp_slide import band_halfwidth  # noqa: E402

plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False})
SPRITE_DIR = ROOT / "docs" / "修订图件" / "车辆素材"
SPRITES = {k: np.asarray(Image.open(SPRITE_DIR / (k + ".png")).convert("RGBA"))
           for k in ("蓝", "绿", "黄", "银", "橙红")}
COL = ["#3f7d3f", "#c08f24", "#2b8fb5", "#8c5aa8"]


def sprite(ax, key, x, y, yaw, L, W, z=6):
    img = SPRITES[key]
    trans = (Affine2D().rotate_deg(np.degrees(yaw) + 180.0).translate(x, y)
             + ax.transData)
    ax.imshow(img, extent=(-L / 2, L / 2, -W / 2, W / 2), transform=trans,
              zorder=z, interpolation="bilinear")


def main(paths):
    n = len(paths)
    fig, axs = plt.subplots(1, n, figsize=(5.4 * n, 3.2), dpi=170)
    for ax, pth in zip(np.atleast_1d(axs), paths):
        d = json.loads(Path(pth).read_text("utf8"))
        spec = REG.spec_for(d["dataset"])
        img, ext = BG.load(d["dataset"], d["recording"], spec.data_dir)
        ts = d["target_state"]
        ex, ez = ts["pos"]
        modes = sorted(d["modes"], key=lambda m: -m["prob"])[:3]
        allp = [list(ts["pos"])] + [m["xy"][-1] for m in modes]
        P = np.asarray(allp)
        lo, hi = P.min(0), P.max(0)
        c = np.asarray([ex, ez]) * 0.45 + (lo + hi) / 2 * 0.55
        span = max((hi - lo).max() * 1.45, float(os.environ.get("SPAN", "18")))
        asp = float(os.environ.get("ASPECT", "1"))
        c = c + np.asarray([0.0, float(os.environ.get("DY", "0"))])
        ax.imshow(np.asarray(img)[..., :3], extent=ext, origin="upper", zorder=0)
        ax.set(xlim=(c[0] - span / 2, c[0] + span / 2),
               ylim=(c[1] + span / asp / 2, c[1] - span / asp / 2),
               xticks=[], yticks=[])
        ax.set_aspect("equal")
        for k, m in enumerate(modes):
            xy = np.asarray(m["xy"], dtype=float)
            cov = np.asarray(m["cov"], dtype=float)
            hw = band_halfwidth(xy, cov)
            tang = np.gradient(xy, axis=0)
            nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
            a, b = xy + nrm * hw[:, None], xy - nrm * hw[:, None]
            ax.fill(np.r_[a[:, 0], b[::-1, 0]], np.r_[a[:, 1], b[::-1, 1]],
                    color=COL[k], alpha=0.20, lw=0, zorder=2)
            ax.plot(np.r_[ex, xy[:, 0]], np.r_[ez, xy[:, 1]], color=COL[k],
                    lw=0.9 + 7 * m["prob"], zorder=4)
            ax.text(xy[-1, 0], xy[-1, 1], "%.1fm" % hw[-1], fontsize=6,
                    color=COL[k], zorder=9)
        hist = np.asarray(d["history"])
        ax.plot(hist[:, 0], hist[:, 1], "w", lw=2.0, zorder=6)
        for tid, nn in d["neighbors"].items():
            if abs(nn["pos"][0] - ex) < span and abs(nn["pos"][1] - ez) < span:
                sprite(ax, "银", nn["pos"][0], nn["pos"][1], nn["yaw"],
                       nn["l"], nn["w"], z=7)
        sprite(ax, "蓝", ex, ez, ts["yaw"], ts["l"], ts["w"], z=8)
        ax.set_title("%s r%d f%d t%d  pu=%.3f v=%.1f"
                     % (d["dataset"], d["recording"], d["frame"], d["target"],
                        d["p_unknown"], ts["v"]), fontsize=8)
    fig.tight_layout()
    out = "/sessions/magical-inspiring-shannon725496/mnt/outputs/cands2.png"
    fig.savefig(out)
    print("ok", out)


if __name__ == "__main__":
    main(sys.argv[1:])
