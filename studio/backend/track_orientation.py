"""Track 水平主方向（yaw）估计 —— SAM3D 替换资产的朝向自动对齐。

背景（021 T13 实测）：
    这份 4DGS 数据把**世界朝向烘焙进了逐帧 dynamic 高斯**的坐标里 ——
    `dynamic_objects/frame_XXXX_objects.json` 的 `pose_world` 旋转是单位阵，
    物体形状本身就朝着世界方向。因此把某 track 各帧的动态高斯点按帧中心化后
    拼起来，在 XZ 平面做 PCA，第一主成分就是原车长轴的水平方向。

PCA 只能给出**无向轴**（mod 180°），“车头朝前还是朝后”在几何上不可区分；
调用方用两个候选各渲一帧、和 GT / 原渲染比 PSNR（或 IoU）决定 180° 翻转。

本模块只依赖 numpy + plyfile，不做渲染，便于单测。
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

try:  # plyfile 在 studio 环境里一定有；单独 import 失败时返回 ok=False 而不是崩
    from plyfile import PlyData
except Exception:  # noqa: BLE001
    PlyData = None

# 多视角 composite id 编码，与 dggt_engine / track_manager 保持一致
VIEW_ID_STRIDE = 1000000


def yaw_matrix_deg(deg: float) -> np.ndarray:
    """绕物体局部 Y（上）轴旋转 deg 度的 3x3 矩阵。

    渲染顺序是 `local = model_corr @ canonical`，位姿再作用到 local；
    所以“把资产长轴从 +Z 转到 yaw 方向”的修正是 `R_y(yaw) @ model_corr`。
    对 XZ 平面：R_y(θ) @ [0,0,1] = [sinθ, 0, cosθ]。
    """
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]], dtype=np.float32)


def compose_model_corr(base_corr: Optional[np.ndarray], yaw_deg: Optional[float]) -> Optional[np.ndarray]:
    """把 yaw 偏移叠加到已有的 model_corr 上（`R_yaw @ base`）。"""
    if base_corr is None:
        return None
    base = np.asarray(base_corr, dtype=np.float32).reshape(3, 3)
    if yaw_deg is None:
        return base
    return (yaw_matrix_deg(float(yaw_deg)) @ base).astype(np.float32)


def _wrap180(deg: float) -> float:
    """把角度折到 [0, 180)。"""
    return float(deg) % 180.0


def _read_track_xz(ply_path: str, raw_id: int) -> Optional[np.ndarray]:
    """读一帧 dynamic PLY 中 raw_id 的高斯 (x,z)；没有则 None。"""
    if PlyData is None or not os.path.exists(ply_path):
        return None
    try:
        v = PlyData.read(ply_path)["vertex"]
    except Exception:  # noqa: BLE001
        return None
    names = v.data.dtype.names or ()
    if "object_id" not in names:
        return None
    try:
        oid = np.asarray(v["object_id"])
        mask = oid == int(raw_id)
        if not np.any(mask):
            return None
        x = np.asarray(v["x"])[mask].astype(np.float64)
        z = np.asarray(v["z"])[mask].astype(np.float64)
    except Exception:  # noqa: BLE001
        return None
    xz = np.stack([x, z], axis=1)
    good = np.isfinite(xz).all(axis=1)
    xz = xz[good]
    return xz if len(xz) >= 8 else None


def _pca_axis_xz(xz: np.ndarray, trim_percentile: float = 99.5) -> Optional[Dict[str, float]]:
    """XZ 平面 PCA。返回无向轴角（0~180，从 +Z 往 +X 量）与特征值比。"""
    if xz is None or len(xz) < 8:
        return None
    q = np.asarray(xz, dtype=np.float64)
    # 以帧内中位数为中心（物体局部点通常已中心化，这里再兜一层）
    q = q - np.median(q, axis=0, keepdims=True)
    if trim_percentile is not None and 50.0 < float(trim_percentile) < 100.0:
        r = np.linalg.norm(q, axis=1)
        lim = np.percentile(r, float(trim_percentile))
        keep = r <= max(lim, 1e-6)
        if int(keep.sum()) >= 8:
            q = q[keep]
    q = q - q.mean(axis=0, keepdims=True)
    cov = (q.T @ q) / max(1, len(q))
    try:
        evals, evecs = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return None
    u = evecs[:, 1]  # 升序：最大特征值对应的主方向
    ratio = float(evals[1] / max(float(evals[0]), 1e-9))
    yaw = math.degrees(math.atan2(float(u[0]), float(u[1])))
    return {
        "axis_yaw_deg": _wrap180(yaw),
        "eig_ratio": ratio,
        "eig_max": float(evals[1]),
        "eig_min": float(evals[0]),
        "n": int(len(q)),
    }


def _frame_raw_view(renderer, raw_id: int) -> Tuple[int, int]:
    """把 TrackManager 的 raw/composite id 拆成 (view, raw_object_id)。"""
    nv = int(getattr(renderer, "num_views", 1) or 1)
    rid = int(raw_id)
    if nv > 1 and rid >= VIEW_ID_STRIDE:
        return rid // VIEW_ID_STRIDE, rid % VIEW_ID_STRIDE
    return 0, rid


def estimate_track_axis_yaw(tm, track_id: int, frames: Optional[List[int]] = None,
                            max_points_per_frame: int = 60000,
                            trim_percentile: float = 99.5) -> Dict:
    """估计某 track 的水平长轴方向（无向，0~180°）。

    Args:
        tm: TrackManager
        track_id: 目标 track
        frames: 参与估计的帧；默认该 track 的所有检测帧
        max_points_per_frame: 单帧点数上限（大 track 下采样，避免单帧压过其它帧）
        trim_percentile: 半径裁剪百分位（去掉离群高斯）

    Returns dict:
        ok, axis_yaw_deg, supplement_deg (=180-axis，即与 +Z 的钝角，便于和手工量测对照),
        front_candidates_deg=[axis, axis+180], eig_ratio, n_points, frames, per_frame.
    """
    tid = int(track_id)
    renderer = getattr(tm, "renderer", None)
    if renderer is None:
        return {"ok": False, "reason": "no renderer", "track_id": tid}
    if frames is None:
        frames = sorted(int(f) for f in tm.get_track_frames(tid)) if hasattr(tm, "get_track_frames") else []
    frames = [int(f) for f in frames]
    if not frames:
        return {"ok": False, "reason": "track 没有检测帧", "track_id": tid, "frames": []}

    dyn_dir = getattr(renderer, "dynamic_dir", None)
    pooled: List[np.ndarray] = []
    per_frame: List[Dict] = []
    used_frames: List[int] = []
    for f in frames:
        raw = tm.get_raw_object_id(tid, f)
        if raw is None:
            continue
        view, raw_id = _frame_raw_view(renderer, raw)
        try:
            flat = int(renderer.flat_index(int(f), int(view)))
        except Exception:  # noqa: BLE001
            flat = int(f)
        ply_path = os.path.join(str(dyn_dir), f"frame_{flat:04d}_dynamic.ply")
        xz = _read_track_xz(ply_path, int(raw_id))
        if xz is None:
            continue
        if max_points_per_frame and len(xz) > int(max_points_per_frame):
            step = int(math.ceil(len(xz) / float(max_points_per_frame)))
            xz = xz[::step]
        info = _pca_axis_xz(xz, trim_percentile=trim_percentile)
        if info is None:
            continue
        per_frame.append({"frame": int(f), "view": int(view), "raw_object_id": int(raw_id),
                          "axis_yaw_deg": round(float(info["axis_yaw_deg"]), 2),
                          "eig_ratio": round(float(info["eig_ratio"]), 2),
                          "n": int(info["n"])})
        used_frames.append(int(f))
        # per-frame 中心化后再拼接：否则帧间平移会把 PCA 拉向运动方向
        q = xz - np.median(xz, axis=0, keepdims=True)
        pooled.append(q)

    if not pooled:
        return {"ok": False, "reason": "没有可用的 dynamic 高斯点", "track_id": tid,
                "frames": frames, "per_frame": per_frame}

    allq = np.concatenate(pooled, axis=0)
    info = _pca_axis_xz(allq, trim_percentile=trim_percentile)
    if info is None:
        return {"ok": False, "reason": "PCA 失败", "track_id": tid,
                "frames": used_frames, "per_frame": per_frame}

    axis = float(info["axis_yaw_deg"])
    # 圆周平均（doubled angle）作为稳健参考：处理 0/180 附近的角度折返
    try:
        z = np.mean([float(p["n"]) * np.exp(2j * math.radians(float(p["axis_yaw_deg"])))
                     for p in per_frame])
        med_axis = _wrap180(math.degrees(np.angle(z)) / 2.0)
    except Exception:  # noqa: BLE001
        med_axis = axis

    return {
        "ok": True,
        "track_id": tid,
        "source": "dynamic_gaussians_xz_pca",
        "axis_yaw_deg": round(axis, 2),
        "axis_yaw_rad": round(math.radians(axis), 5),
        "supplement_deg": round(_wrap180(180.0 - axis), 2),
        "front_candidates_deg": [round(axis, 2), round((axis + 180.0) % 360.0, 2)],
        "median_axis_yaw_deg": round(med_axis, 2),
        "eig_ratio": round(float(info["eig_ratio"]), 3),
        "n_points": int(info["n"]),
        "frames": used_frames,
        "per_frame": per_frame,
    }


def estimate_track_motion_yaw(tm, track_id, frame_idx=None, window=6,
                              local_window=2, min_step=0.20, min_total=1.2,
                              min_straightness=0.80):
    """用**轨迹位移方向**估计物体水平朝向（无向轴，0~180°）。

    为什么优先于高斯点 PCA：逐帧 dynamic 高斯是各帧独立拟合的，遮挡/稀疏会让 XZ 点云
    接近各向同性（实测 eig_ratio≈1.5、逐帧轴散布 ±7°），PCA 主轴因此系统性偏 5~15°。
    018 T5 实测：真值 0.2°（沿 +Z 直行），PCA 报 169.88° → 车身歪 10.1°。

    位移先转到**物体局部系**再取角（dynamic PLY 的点也存在局部系里），
    因此 pose 旋转不是单位阵的数据同样成立。

    Returns:
        ok, source="track_motion", axis_yaw_deg, straightness(0~1),
        total_disp, n_steps, frames=[...], reason
    """
    tid = int(track_id)
    raw = getattr(tm, "track_raw_poses", None) or {}
    poses = raw.get(tid) or {}
    frames = sorted(int(f) for f in poses)
    if len(frames) < 3:
        return {"ok": False, "reason": "轨迹点不足", "track_id": tid, "n_frames": len(frames)}

    steps = []
    for a, b in zip(frames, frames[1:]):
        try:
            Ta = np.asarray(poses[a], dtype=np.float64).reshape(4, 4)
            Tb = np.asarray(poses[b], dtype=np.float64).reshape(4, 4)
        except Exception:  # noqa: BLE001
            continue
        d = Tb[:3, 3] - Ta[:3, 3]
        d[1] = 0.0
        d = Ta[:3, :3].T @ d                      # 世界位移 → 物体局部系
        n = float(math.hypot(d[0], d[2]))
        if n < float(min_step):                    # 抖动/静止不算方向
            continue
        steps.append((float((a + b) / 2.0), math.atan2(float(d[0]), float(d[2])), n))
    if not steps:
        return {"ok": False, "reason": "没有有效位移", "track_id": tid, "n_steps": 0}

    use = steps
    if frame_idx is not None:
        near = [s for s in steps if abs(s[0] - float(frame_idx)) <= float(local_window)]
        if near:
            use = near                            # 转弯时用替换帧附近的局部方向
    w = np.asarray([s[2] for s in use], dtype=np.float64)
    total = float(w.sum())
    hz = np.asarray([s[1] for s in use], dtype=np.float64)
    z = complex(float((w * np.cos(2.0 * hz)).sum()), float((w * np.sin(2.0 * hz)).sum()))
    straight = float(abs(z) / max(total, 1e-9))
    mean = float(math.degrees(math.atan2(z.imag, z.real)) / 2.0) % 180.0
    ok = bool(total >= float(min_total) and straight >= float(min_straightness))
    out = {
        "ok": ok,
        "track_id": tid,
        "source": "track_motion",
        "axis_yaw_deg": round(mean, 2),
        "straightness": round(straight, 3),
        "total_disp": round(total, 3),
        "n_steps": int(len(use)),
        "frames": [int(frames[0]), int(frames[-1])],
    }
    if not ok:
        out["reason"] = ("位移太小(可能是静止物体)" if total < float(min_total)
                         else "轨迹不直(转弯)")
    return out


def estimate_track_travel_yaw(tm, track_id, frame_idx=None, window=3,
                              min_step=0.20, min_total=0.6):
    """轨迹的**有向**世界朝向（deg，-180~180）——用来决定"车头朝哪一边"。

    与 `estimate_track_motion_yaw` 的区别：那个返回**无向轴**（mod 180，只解决"车身
    长轴在哪"），这个返回**有向**切向（解决"车头朝前还是朝后"）。车正常向前开时，
    车头方向 = 运动方向，所以用这个就能确定性定出 model_corr 的 180° 那一半，
    不需要再用 PSNR 在正/反两个候选里猜（实测两者只差 0.05~0.15 dB，等于抛硬币）。

    Returns:
        ok, yaw_deg（世界系，+Z 为 0，绕 Y 逆时针）, straightness, total_disp, n_steps
    """
    tid = int(track_id)
    poses = (getattr(tm, "track_raw_poses", None) or {}).get(tid) or {}
    frames = sorted(int(f) for f in poses)
    if len(frames) < 2:
        return {"ok": False, "reason": "轨迹点不足", "track_id": tid, "n_frames": len(frames)}

    steps = []
    for a, b in zip(frames, frames[1:]):
        try:
            Ta = np.asarray(poses[a], dtype=np.float64).reshape(4, 4)
            Tb = np.asarray(poses[b], dtype=np.float64).reshape(4, 4)
        except Exception:  # noqa: BLE001
            continue
        d = Tb[:3, 3] - Ta[:3, 3]                 # 世界位移（不做局部系变换：这里要的是世界朝向）
        d[1] = 0.0
        n = float(math.hypot(d[0], d[2]))
        if n < float(min_step):
            continue
        steps.append((float((a + b) / 2.0), math.atan2(float(d[0]), float(d[2])), n))
    if not steps:
        return {"ok": False, "reason": "没有有效位移", "track_id": tid, "n_steps": 0}

    use = steps
    if frame_idx is not None:
        near = [s for s in steps if abs(s[0] - float(frame_idx)) <= float(window)]
        if near:
            use = near
    w = np.asarray([st[2] for st in use], dtype=np.float64)
    hz = np.asarray([st[1] for st in use], dtype=np.float64)
    total = float(w.sum())
    z = complex(float((w * np.cos(hz)).sum()), float((w * np.sin(hz)).sum()))
    yaw = math.degrees(math.atan2(z.imag, z.real))
    straight = float(abs(z) / max(total, 1e-9))
    ok = bool(total >= float(min_total))
    return {
        "ok": ok,
        "track_id": tid,
        "source": "track_motion_signed",
        "yaw_deg": round(float(yaw), 2),
        "straightness": round(straight, 3),
        "total_disp": round(total, 3),
        "n_steps": int(len(use)),
        "reason": None if ok else "位移太小(可能是静止物体)",
    }
