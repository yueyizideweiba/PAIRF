# -*- coding: utf-8 -*-
"""四个 LevelX 数据集的最小 CSV 合成夹具（只用于单元测试）。

生成一份 recording（默认 id=1，25 fps，10 帧），两辆车：
  * track 1（ego）：x=0，沿 +z 以 10 m/s 前进
  * track 2（other）：x=3.5，沿 +z 以 8 m/s 前进，第 5 帧**故意缺失**（测 valid_mask）
highD 走旧字段（`x,y,width,height`，其中 width 是车长、height 是车宽，与真实 highD 一致）；
inD/rounD/exiD 走新字段（`xCenter,yCenter,heading,width,length`），heading 用**度**，
用于验证"静止时按数值范围判单位"的既有语义。
"""
from __future__ import annotations

import csv
import os
from typing import Dict

LEGACY = {"highD"}
NEW = {"inD", "rounD", "exiD"}
TRACKS_META = ("recordingId", "trackId", "class", "width", "length")
REC_META = ("recordingId", "frameRate", "duration", "numFrames")


def make_recording(root: str, dataset: str, recording_id: int = 1, n_frames: int = 10,
                   fps: float = 25.0, missing: int = 5, ego_start: int = 0
                   ) -> Dict[str, str]:
    """写一个 recording 的三个 CSV，返回目录与文件路径。"""
    os.makedirs(root, exist_ok=True)
    rid = int(recording_id)
    legacy = dataset in LEGACY
    tracks = os.path.join(root, "%02d_tracks.csv" % rid)
    tracks_meta = os.path.join(root, "%02d_tracksMeta.csv" % rid)
    rec_meta = os.path.join(root, "%02d_recordingMeta.csv" % rid)
    if legacy:
        head = ["frame", "id", "x", "y", "width", "height", "xVelocity", "yVelocity",
                "recordingId"]
    else:
        head = ["frame", "trackId", "xCenter", "yCenter", "heading", "width", "length",
                "xVelocity", "yVelocity", "recordingId"]
    with open(tracks, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(head)
        for f in range(int(n_frames)):
            v = 10.0
            if f >= int(ego_start):
                x, y = 0.0, v * f / fps
                wr.writerow(([f, 1, x, y, 4.5, 2.0, 0.0, v, rid] if legacy else
                             [f, 1, x, y, 90.0, 2.0, 4.5, 0.0, v, rid]))
            if f != int(missing):
                v2 = 8.0
                x2, y2 = 3.5, v2 * f / fps - 5.0
                wr.writerow(([f, 2, x2, y2, 4.5, 2.0, 0.0, v2, rid] if legacy else
                             [f, 2, x2, y2, 90.0, 2.0, 4.5, 0.0, v2, rid]))
    with open(tracks_meta, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(TRACKS_META)
        wr.writerow((rid, 1, "Car", 2.0, 4.5))
        wr.writerow((rid, 2, "Car", 2.0, 4.5))
    with open(rec_meta, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(REC_META)
        wr.writerow((rid, fps, n_frames / fps, n_frames))
    return {"root": root, "tracks": tracks, "tracks_meta": tracks_meta,
            "recording_meta": rec_meta, "recording_id": rid}


def make_all(root: str, **kwargs) -> Dict[str, Dict[str, str]]:
    """四个数据集各写一份（各自子目录）。"""
    out = {}
    for ds in ("highD", "inD", "rounD", "exiD"):
        out[ds] = make_recording(os.path.join(root, ds), ds, **kwargs)
    return out
