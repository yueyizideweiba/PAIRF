#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 1 冒烟：四数据集预检 + 真实 recording 只读加载 + 统一窗口。

产物 `output/migration/stage01/`：
  preflight.json  四个数据集的目录、recording 数、文件/列/帧数/fps/可用轨迹
  smoke.json      每个可用数据集**实际读取**的第一个 recording 与构建出的 SceneWindow 摘要
  pending.json    不存在或不可用的数据集（带原因，不伪造成功）

用法：
    $PY tools/stage01_smoke.py
    $PY tools/stage01_smoke.py --datasets highD,inD
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(ROOT, "output", "migration", "stage01")
DATASETS = ("highD", "inD", "rounD", "exiD")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--future-frames", type=int, default=30)
    ap.add_argument("--history-frames", type=int, default=50)
    ap.add_argument("--max-recordings", type=int, default=3,
                    help="预检时逐条深扫描的 recording 数（其余只列文件）")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import avf_config as C
    from experiments import dataset_registry as reg
    from experiments import levelx_adapter as LA
    from experiments import window_selector as WS

    cfg = C.load_config()
    names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    preflight, smoke, pending = {}, {}, {}
    for ds in names:
        info = reg.preflight_dataset(ds, config=cfg, deep=int(args.max_recordings))
        preflight[ds] = info
        if not info.get("exists"):
            pending[ds] = {"reason": "data_dir 不存在", "data_dir": info["data_dir"]}
            print("%-6s PENDING（目录不存在：%s）" % (ds, info["data_dir"]))
            continue
        ids = [int(r["recording_id"]) for r in info.get("recordings") or []]
        if not ids:
            pending[ds] = {"reason": "目录里没有 recording", "data_dir": info["data_dir"]}
            print("%-6s PENDING（无 recording）" % ds)
            continue
        # 选一个可用的 recording：优先信息最全的
        deep = [r for r in info["recordings"] if r.get("status") in ("ok", "degraded")]
        rid = int(deep[0]["recording_id"]) if deep else int(ids[0])
        try:
            rec = LA.read_recording(ds, info["data_dir"], rid)
        except Exception as exc:  # noqa: BLE001
            pending[ds] = {"reason": "读取失败：%r" % (exc,), "recording_id": rid}
            print("%-6s FAILED（rec %s：%r）" % (ds, rid, exc))
            continue
        nf = int(rec["num_frames"])
        # 自动选窗（只用历史信息打分）；失败则退化为"末尾留足未来"的窗口
        cand = WS.auto_select(rec, n_windows=1, radius_m=80.0, min_others=1,
                              history_frames=int(args.history_frames),
                              future_frames=int(args.future_frames))
        if cand:
            ego, cur = int(cand[0]["ego_id"]), int(cand[0]["current_frame"])
            sel_reason = cand[0]["reason"]
        else:
            # 退化：选"未来帧足够多"的最长轨迹与尽量晚的当前帧
            best = None
            for tid, tr in rec["tracks"].items():
                frames = sorted(tr)
                for f in reversed(frames):
                    fut = sum(1 for x in range(f + 1, f + 1 + int(args.future_frames)) if x in tr)
                    if fut >= 5:
                        cand_key = (len(tr), f)
                        if best is None or cand_key > best[0]:
                            best = (cand_key, int(tid), int(f))
                        break
            if best is None:
                raise RuntimeError("没有轨迹同时满足历史与未来帧要求")
            _, ego, cur = best
            sel_reason = "auto_select 无候选，退化：ego=最长轨迹，current=num_frames-future-1"
        try:
            win = LA.build_window(ds, rid, current_frame=cur, ego_id=ego,
                                  history_frames=int(args.history_frames),
                                  future_frames=int(args.future_frames),
                                  data_dir=info["data_dir"], config=cfg)
            summ = win.summary()
            smoke[ds] = {"data_dir": info["data_dir"], "recording_id": rid,
                         "num_frames": nf, "fps": rec["fps"],
                         "format": rec["format"], "tracks_in_recording": rec["track_count"],
                         "selection": {"ego": ego, "current_frame": cur,
                                       "reason": sel_reason},
                         "window": summ}
            print("%-6s OK  rec=%s fps=%.1f tracks=%d frames=%d｜window tracks=%d "
                  "history=%d future=%d map=%s"
                  % (ds, rid, rec["fps"], rec["track_count"], nf,
                     summ["tracks"], summ["history_frames"], summ["future_frames"],
                     summ["map_status"]))
        except Exception as exc:  # noqa: BLE001
            pending[ds] = {"reason": "建窗失败：%r" % (exc,), "recording_id": rid}
            print("%-6s FAILED（建窗：%r）" % (ds, exc))

    with open(os.path.join(OUT, "preflight.json"), "w", encoding="utf-8") as fh:
        json.dump(preflight, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "smoke.json"), "w", encoding="utf-8") as fh:
        json.dump(smoke, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "pending.json"), "w", encoding="utf-8") as fh:
        json.dump(pending, fh, ensure_ascii=False, indent=2)
    print("\n写入 %s（preflight/smoke/pending）" % OUT)
    return 0 if smoke else 1


if __name__ == "__main__":
    raise SystemExit(main())
