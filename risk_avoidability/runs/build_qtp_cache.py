"""构建 QTP 训练/验证/测试样本缓存（按 recording 划分，可复用）。

用法（在仓库根）：
    python runs/build_qtp_cache.py --n-per-rec 200 --stride 15 --out runs/cache/qtp_v2.pkl

划分（与 runs/models/qtp_recording_holdout.json 的协议一致，按 recording）：
    train 0-5 · val 6-7 · test 12-15；highD 文件号 = id+1。

每个 (dataset, recording) 的样本单独落盘到 runs/cache/parts/，重复运行只补缺失的，
所以中断后重跑很快。
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "highD_inD_exiD_rounD")
os.environ.setdefault("AVF_DATA_HIGHD",
                      os.path.join(D, "highD-dataset", "highD-dataset-v1.0", "data"))
os.environ.setdefault("AVF_DATA_IND", os.path.join(D, "inD-dataset", "data"))
os.environ.setdefault("AVF_DATA_ROUND", os.path.join(D, "rounD-dataset", "data"))
os.environ.setdefault("AVF_DATA_EXID", os.path.join(D, "exiD-dataset", "data"))
os.environ.setdefault("RISK_REPO_ROOT", ROOT)
sys.path.insert(0, ROOT)

import avf_config as C                                    # noqa: E402
from experiments import dataset_registry as REG           # noqa: E402
from experiments.prediction import training_data as TD    # noqa: E402

DATASETS = ("inD", "rounD", "highD", "exiD")
DOMAINS = {"inD": 0, "rounD": 1, "highD": 2, "exiD": 3}
SPLITS = {"train": [0, 1, 2, 3, 4, 5], "val": [6, 7], "test": [12, 13, 14, 15]}
HIST = 12
HORIZON = 3.0
DT = 0.2


def rec_meta(ds: str, rid: int):
    cfg = C.load_config()
    dd = REG.resolve_data_dir(ds, cfg)
    file_id = int(rid) + (1 if ds == "highD" else 0)   # highD 文件号从 01 开始
    return dd, file_id


def build_part(args):
    """一个 (dataset, recording) → 样本列表。"""
    ds, rid, n, stride, hist = args
    dd, file_id = rec_meta(ds, rid)
    t0 = time.time()
    try:
        wins = TD.windows_for_recording(ds, file_id, data_dir=dd, config=C.load_config(),
                                        n_samples=n, stride=stride,
                                        history_frames=hist, horizon_s=HORIZON)
    except Exception as exc:                    # 文件缺失/解析失败 → 空
        print("  !! %s r%d (file %d): %r" % (ds, rid, file_id, exc)[:120], flush=True)
        return args, []
    out = []
    for w in wins:
        s = TD.sample_from_window(w, dt_pred=DT, max_hist=hist, horizon_s=HORIZON)
        if s is not None:
            s.meta["domain"] = DOMAINS[ds]
            s.meta["split_recording"] = int(rid)
            out.append(s)
    print("  %-5s r%-2d file=%-2d h=%-2d wins=%-4d samples=%-4d  %.1fs"
          % (ds, rid, file_id, hist, len(wins), len(out), time.time() - t0), flush=True)
    return args, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-rec", type=int, default=200)
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--val-n", type=int, default=80)
    ap.add_argument("--test-n", type=int, default=80)
    ap.add_argument("--history", type=int, default=12,
                    help="历史帧数；20 帧 = 4 s 历史（默认 12 = 2.4 s）")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "cache", "qtp_v2.pkl"))
    ap.add_argument("--parts", default=os.path.join(ROOT, "runs", "cache", "parts"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--no-bundle", action="store_true",
                    help="只写分片，不打包成单个 pkl（内存不够时用）")
    a = ap.parse_args()

    os.makedirs(a.parts, exist_ok=True)
    tasks = []
    for split, recs in SPLITS.items():
        n = {"train": a.n_per_rec, "val": a.val_n, "test": a.test_n}[split]
        for ds in DATASETS:
            for rid in recs:
                tasks.append((split, ds, rid, n, a.stride, a.history))

    bundles = {"train": [], "val": [], "test": []}
    counts = {"train": 0, "val": 0, "test": 0}
    t_all = time.time()
    # 同一 dataset 的 recording 串行（共享 OS 缓存），dataset 之间并行
    by_ds = {}
    for split, ds, rid, n, stride, hist in tasks:
        by_ds.setdefault(ds, []).append((split, rid, n, stride, hist))

    import concurrent.futures as cf
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {}
        for ds, items in by_ds.items():
            for split, rid, n, stride, hist in items:
                part = os.path.join(a.parts, "%s_r%02d_%s_n%d_s%d_h%d.pkl"
                                    % (ds, rid, split, n, stride, hist))
                if os.path.isfile(part) and not a.rebuild:
                    with open(part, "rb") as fh:
                        got = pickle.load(fh)
                    counts[split] += len(got)
                    if not a.no_bundle:
                        bundles[split].extend(got)
                    print("  reuse %s (%d)" % (os.path.basename(part), len(got)), flush=True)
                    continue
                futs[ex.submit(build_part, (ds, rid, n, stride, hist))] = (split, part)
        for fut in cf.as_completed(futs):
            split, part = futs[fut]
            args, samples = fut.result()
            with open(part, "wb") as fh:
                pickle.dump(samples, fh)
            counts[split] += len(samples)
            if not a.no_bundle:
                bundles[split].extend(samples)

    if a.no_bundle:
        print("\ntrain=%d val=%d test=%d (分片已写入 %s，未打包)"
              % (counts["train"], counts["val"], counts["test"], a.parts))
        return

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    payload = {"train": bundles["train"], "val": bundles["val"], "test": bundles["test"],
               "protocol": {"train_recordings": SPLITS["train"], "val_recordings": SPLITS["val"],
                            "test_recordings": SPLITS["test"], "n_per_rec": a.n_per_rec,
                            "stride": a.stride, "history_frames": a.history,
                            "horizon_s": HORIZON, "dt": DT, "datasets": list(DATASETS),
                            "highd_index_offset": 1, "by": "recording"}}
    with open(a.out, "wb") as fh:
        pickle.dump(payload, fh)
    print("\ntrain=%d val=%d test=%d → %s  (%.1f min)"
          % (len(bundles["train"]), len(bundles["val"]), len(bundles["test"]), a.out,
             (time.time() - t_all) / 60.0))


if __name__ == "__main__":
    main()
