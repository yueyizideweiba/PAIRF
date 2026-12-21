#!/usr/bin/env python
"""候选案例速览：一张图里并排画几个 QTP 案例（只用来挑案例）。"""
from __future__ import annotations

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

plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False})
SPRITE_DIR = ROOT / "docs" / "修订图件" / "车辆素材"
SPRITES = {k: np.asarray(Image.open(SPRITE_DIR / (k + ".png")).convert("RGBA"))
           for k in ("蓝", "绿", "黄", "银", "橙红")}
COL = ["#3f7d3f", "#c08f24", "#2b8fb5", "#8c5aa8", "#a1503f", "#4b6b7a"]


def sprite(ax, key, x, y, yaw, L, W, z=6):
    img = SPRITES[key]
    trans = (Affine2D().rotate_deg(np.degrees(yaw) + 180.0).translate(x, y)
             + ax.transData)
    ax.imshow(img, extent=(-L / 2, L / 2, -W / 2, W / 2), transform=trans,
              zorder=z, interpolation="bilinear")


def main(paths):
    n = len(paths)
    fig, axs = plt.subplots(1, n, figsize=(4.2 * n, 4.4), dpi=170)
    for ax, pth in zip(np.atleast_1d(axs), paths):
        import json
        d = json.loads(Path(pth).read_text("utf8"))
        spec = REG.spec_for(d["dataset"])
        img, ext = BG.load(d["dataset"], d["recording"], spec.data_dir)
        ts = d["target_state"]
        ex, ez = ts["pos"]
        pts = [list(ts["pos"])] + [m["xy"][-1] for m in d["modes"]] + \
              [n_["pos"] for n_ in d["neighbors"].values()]
        P = np.asarray(pts)
        keep = (np.abs(P[:, 0] - ex) < 60) & (np.abs(P[:, 1] - ez) < 60)
        P = P[keep]
        lo, hi = P.min(0), P.max(0)
        c = np.asarray([ex, ez]) + np.asarray([0.0, -3.0])
        span = max((hi - lo).max() * 1.25, float(__import__("os").environ.get("SPAN","40")))
        ax.imshow(np.asarray(img)[..., :3], extent=ext, origin="upper", zorder=0)
        ax.set(xlim=(c[0] - span / 2, c[0] + span / 2),
               ylim=(c[1] + span / 2, c[1] - span / 2), xticks=[], yticks=[])
        ax.set_aspect("equal")
        for k, m in enumerate(sorted(d["modes"], key=lambda m: -m["prob"])[:4]):
            xy = np.asarray(m["xy"])
            ax.plot(np.r_[ex, xy[:, 0]], np.r_[ez, xy[:, 1]], color=COL[k],
                    lw=0.8 + 6 * m["prob"], zorder=4)
        hist = np.asarray(d["history"])
        ax.plot(hist[:, 0], hist[:, 1], "w", lw=2.0, zorder=6)
        for k_, (tid, col) in enumerate(list(d["neighbors"].items())[:12]):
            nn = d["neighbors"][tid]
            if abs(nn["pos"][0] - ex) < span and abs(nn["pos"][1] - ez) < span:
                sprite(ax, "银", nn["pos"][0], nn["pos"][1], nn["yaw"],
                       nn["l"], nn["w"], z=7)
        sprite(ax, "蓝", ex, ez, ts["yaw"], ts["l"], ts["w"], z=8)
        ax.set_title("%s r%d f%d t%d\npu=%.3f v=%.1f  top=%.2f"
                     % (d["dataset"], d["recording"], d["frame"], d["target"],
                        d["p_unknown"], ts["v"],
                        max(m["prob"] for m in d["modes"])), fontsize=8)
    fig.tight_layout()
    fig.savefig("/sessions/magical-inspiring-shannon725496/mnt/outputs/cands.png")
    print("ok")


if __name__ == "__main__":
    main(sys.argv[1:])
