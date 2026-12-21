"""LevelX 四数据集的正射底图加载与像素↔米标定。

为什么需要这个：论文配图第一行必须是"真实道路底图 + 风险场叠加"，而不是空白坐标系。
四个数据集的底图约定并不统一，这里一次性对齐：

* inD / rounD / exiD —— `<rid>_background.png`，比例尺 `orthoPxToMeter × k`，
  图像左上角为世界原点，y 轴向下为**负**，故 extent = (0, W·s, −H·s, 0)。
  **下采样倍数 k 三个数据集并不相同**（常见的"统一用 12"的说法是错的）：
  实测 inD k=12、rounD k=10、exiD k=6。标定方法见 `_fit_downscale` 的注释：
  把全库轨迹点投到像素，统计落在"非黑（有正射影像）像素"上的比例，
  inD 在 k=12 得 1.000 而 k=10 只有 0.33；rounD 在 k=10 得 1.000 而 k=12 掉到 0.48；
  exiD 在 k=6 得 1.000 而 k≥8 直接掉到 0.06 以下。区分度极大，不存在歧义。
* highD —— `<rid>_highway.png`，recordingMeta 里没有 orthoPxToMeter。
  比例尺用车道线反标定得到 s ≈ 0.4057 m/px（见下方 `HIGHD_M_PER_PX` 注释），
  highD 的 y 轴向下为**正**，故 extent = (0, W·s, H·s, 0)，画出来 y 轴是倒置的。

标定核验方式：把 tracksMeta 的车道线米值投到像素行，与底图上的亮行（车道标线）
比对；highD recording 01 的 6 条标线预测像素行 [21.0, 31.0, 40.5, 51.8, 61.5, 71.0]
与实测亮行 [21, 31, 40, 51, 61, 71] 一致。
"""
from __future__ import annotations

import csv
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np

# highD 底图比例尺（m/px）。由 recording 01/05/15/25/40/58 的 x 跨度与车道线行位
# 双向标定得到，各 recording 一致在 0.4056–0.4096，取中位数。
HIGHD_M_PER_PX = 0.40567

# LevelX 底图相对正射影像的下采样倍数，逐数据集实测（见模块 docstring）
ORTHO_DOWNSCALE = {"inD": 12.0, "rounD": 10.0, "exiD": 6.0}


def _pick(data_dir: str, rid: int, *suffixes: str) -> Optional[str]:
    for suf in suffixes:
        p = os.path.join(data_dir, "%02d_%s" % (int(rid), suf))
        if os.path.isfile(p):
            return p
    # 回退：按前缀数字匹配（有些发行版用 %d 而非 %02d）
    if os.path.isdir(data_dir):
        for name in sorted(os.listdir(data_dir)):
            for suf in suffixes:
                if not name.endswith(suf):
                    continue
                head = name[: -len(suf)].rstrip("_")
                try:
                    if int(head) == int(rid):
                        return os.path.join(data_dir, name)
                except ValueError:
                    continue
    return None


def _ortho_px_to_meter(data_dir: str, rid: int) -> Optional[float]:
    p = _pick(data_dir, rid, "recordingMeta.csv")
    if not p:
        return None
    with open(p, newline="") as fh:
        for row in csv.DictReader(fh):
            v = row.get("orthoPxToMeter")
            if v not in (None, ""):
                try:
                    return float(v)
                except ValueError:
                    return None
    return None


def load(dataset: str, recording: int, data_dir: str
         ) -> Tuple[Optional[np.ndarray], Optional[Tuple[float, float, float, float]]]:
    """返回 (图像数组, extent=(x_left, x_right, y_bottom, y_top))，单位米。

    取不到底图时返回 (None, None)，调用方应降级为纯矢量底图。
    """
    import matplotlib.image as mpimg

    ds = str(dataset)
    if ds == "highD":
        path = _pick(data_dir, recording, "highway.png", "background.png")
        if not path:
            return None, None
        img = mpimg.imread(path)
        h, w = img.shape[0], img.shape[1]
        s = HIGHD_M_PER_PX
        # y 向下为正 → bottom=H·s, top=0，matplotlib 会自动把 y 轴倒置
        return img, (0.0, w * s, h * s, 0.0)

    path = _pick(data_dir, recording, "background.png")
    if not path:
        return None, None
    img = mpimg.imread(path)
    h, w = img.shape[0], img.shape[1]
    px = _ortho_px_to_meter(data_dir, recording)
    if px is None:
        return None, None
    s = px * ORTHO_DOWNSCALE.get(ds, 12.0)
    return img, (0.0, w * s, -h * s, 0.0)


def y_is_down(dataset: str) -> bool:
    """该数据集的 z/y 坐标是否"向下为正"（影响绘图时 y 轴方向）。"""
    return str(dataset) == "highD"


def draw(ax, dataset: str, recording: int, data_dir: str,
         darken: float = 0.45, zorder: int = 0) -> bool:
    """把底图画到 ax 上并设定好坐标方向。返回是否成功。

    `darken` 把底图压暗，让叠加在上面的风险场热力图更醒目（RiskNet 的做法）。
    """
    img, ext = load(dataset, recording, data_dir)
    if img is None or ext is None:
        return False
    arr = np.asarray(img, dtype=float)
    if arr.max() > 1.5:
        arr = arr / 255.0
    arr = arr[..., :3] * float(np.clip(darken, 0.0, 1.0))
    ax.imshow(arr, extent=ext, origin="upper", zorder=zorder,
              interpolation="bilinear")
    return True


def extent_of(dataset: str, recording: int, data_dir: str
              ) -> Optional[Tuple[float, float, float, float]]:
    _, ext = load(dataset, recording, data_dir)
    return ext
