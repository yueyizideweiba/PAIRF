#!/usr/bin/env python
"""为一页 PPT 挑 QTP 案例：模态外质量低、又有看得见的分叉。

打分维度
  * pu   —— 模态外质量，越低越好（0.84 那版太离谱）
  * 速度 —— 太慢（<4 m/s）时 3 s 预测只有几米，扇面看不出东西
  * 分叉 —— 前三模态的方向离散度，越大越能体现"多模态"
  * 长度 —— 主模态 3 s 预测长度，兼顾速度

用法：
    python3 tools/scan_qtp_case.py --dataset exiD --recordings 0 1 2 --stride 60
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG, levelx_adapter as LA  # noqa: E402
from experiments.viz import background as BG  # noqa: E402


def coverage(img, ext, x, y, half=9.0):
    """目标附近卫星图是否被完整覆盖（不是瓦片边缘的黑区）。"""
    if img is None:
        return False
    arr = np.asarray(img)[..., :3]
    h, w = arr.shape[:2]
    i = int((x - ext[0]) / (ext[1] - ext[0]) * w)
    j = int((ext[3] - y) / (ext[3] - ext[2]) * h)
    dh = int(half / (ext[3] - ext[2]) * h)
    dw = int(half / (ext[1] - ext[0]) * w)
    i0, i1 = max(i - dw, 0), min(i + dw + 1, w)
    j0, j1 = max(j - dh, 0), min(j + dh + 1, h)
    patch = arr[j0:j1, i0:i1]
    if patch.size == 0 or i0 == 0 or j0 == 0 or i1 == w or j1 == h:
        return False
    return bool((patch.max(axis=2) > 0.02).mean() > 0.985)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="exiD")
    ap.add_argument("--recordings", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--stride", type=int, default=60)
    ap.add_argument("--frames-per-rec", type=int, default=26)
    ap.add_argument("--checkpoint", default="runs/models/qtp.pt")
    ap.add_argument("--out", default="runs/paper/qtp_scan.json")
    a = ap.parse_args()

    from experiments.prediction.predictor_qtp import PredictorQTP

    qtp = PredictorQTP(a.checkpoint, horizon_s=3.0, dt=0.2, max_hist=12)
    cfg = C.load_config()
    dd = REG.resolve_data_dir(a.dataset, cfg)

    rows = []
    for rec in a.recordings:
        r = LA.read_recording(a.dataset, dd, rec)
        img, ext = BG.load(a.dataset, rec, dd)
        tracks = r["tracks"]
        fr = sorted({f for tr in tracks.values() for f in tr})
        if not fr:
            continue
        lo, hi = min(fr), max(fr)
        span = hi - lo
        picks = [lo + int(span * (i + 0.5) / a.frames_per_rec)
                 for i in range(a.frames_per_rec)]
        for f in picks:
            cands = [int(t) for t, tr in tracks.items()
                     if fr[0] <= f and all(x in tr for x in (f, f + 75))]
            for tid in cands[:8]:
                try:
                    win = LA.build_window(a.dataset, rec, f, cands[0],
                                          history_frames=12, future_frames=75,
                                          data_dir=dd, config=cfg,
                                          require_future=True)
                    batch = qtp.predict(dataclasses.replace(
                        win.online_context(), ego_id=tid))
                except Exception:
                    continue
                st = win.history[tid][f]
                L0, W0 = float(st.dimensions[2]), float(st.dimensions[0])
                if not (3.5 <= L0 <= 6.5 and 1.4 <= W0 <= 2.4):
                    continue          # 自行车 / 卡车不画进幻灯片
                if not coverage(img, ext, st.position[0], st.position[1]):
                    continue          # 瓦片边缘的黑区不画进幻灯片
                v = float(np.hypot(*st.velocity))
                modes = sorted(batch.modes, key=lambda m: -m.prob)
                top = np.asarray(modes[0].xy, dtype=float)
                L = float(np.linalg.norm(top[-1] - top[0]))
                # 前三模态的末端方向离散度（度）
                ends = np.asarray([m.xy[-1] for m in modes[:3]], dtype=float)
                hd = np.degrees(np.arctan2(ends[:, 1] - st.position[1],
                                           ends[:, 0] - st.position[0]))
                spread = float(np.abs(np.diff(np.sort(hd))).max()) if len(hd) > 2 else 0.0
                rows.append({"dataset": a.dataset, "recording": rec, "frame": int(f),
                             "target": int(tid), "pu": float(batch.p_unknown),
                             "v": round(v, 2), "top": round(float(modes[0].prob), 3),
                             "L": round(L, 2), "spread": round(spread, 1),
                             "dims": [round(L0, 2), round(W0, 2)],
                             "probs": [round(float(m.prob), 3) for m in modes]})
    rows.sort(key=lambda d: -((1.0 - d["pu"]) * min(d["L"], 18.0) / 18.0
                              * (0.4 + min(d["spread"], 60.0) / 60.0)))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), "utf8")
    print("candidates", len(rows))
    for d in rows[:14]:
        print("pu=%.3f v=%.1f L=%.1f spread=%.0f top=%.2f  %s r%d f%d t%d  %s"
              % (d["pu"], d["v"], d["L"], d["spread"], d["top"], d["dataset"],
                 d["recording"], d["frame"], d["target"], d["probs"]))


if __name__ == "__main__":
    main()
