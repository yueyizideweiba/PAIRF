"""Per-object collision meshes for DGGT 4DGS scenes.

背景
----
DGGT 目前用轴对齐的 OBB（`dynamic_objects/frame_XXXX_objects.json` 里的
`dimensions`）做 SAT 碰撞检测。OBB 对一辆 4.6m 的车来说是 2.4×1.4×4.6 的
大盒子：车头/车尾的斜角、车顶/引擎盖的高度变化、后视镜、行人四肢全被填平，
近距离擦碰会误判。

4DGS 的每帧动态 PLY 已经按 `object_id` 存了该物体的高斯基元，且坐标就在
**物体局部系**（x/y/z 与 dimensions 同序）。因此可以不用重新训练、不用 SAM3D，
直接从这些高斯基元生成每个物体的碰撞代理：

* `hull`  : 以每个高斯中心为点、以 `max(scale)` 为半径做 Minkowski 膨胀，
  再取凸包。快、稳、天然封闭；对车辆能切掉 OBB 的四个角。**本文件已实现**。
* `voxel` / `TSDF` : 把高斯基元按不透明度/尺度栅格化成占用体，填洞后 marching cubes，
  或做多视角 TSDF 融合；可以得到凹形（车门凹槽、货车车厢）。见
  `docs/collision_mesh_plan.md` 的 Phase 2，需要额外的质量门控与凸分解。
* `obb`   : 兜底。高斯太少 / 网格质量差时继续用 OBB，避免漏检。

生成结果写到 `<scene>/colliders/`：
    track_0007.glb          # 局部系碰撞网格
    index.json              # track_id -> 元信息（来源帧、体积、质量、方法）

碰撞查询用凸包 SAT（`convex_sat`），返回 (hit, penetration_depth, axis)，
接口与现有 `dggt.scene_edit.collision_physics.separating_axis` 对齐。

注意：本模块是**离线/准在线**的几何代理生成器，不改变现有 OBB 调用点；
接入方式见文件末尾的 `CollisionBackend` 说明。
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from plyfile import PlyData
import scipy.ndimage as ndi
from scipy.spatial import ConvexHull
import trimesh


# ---------------------------------------------------------------------------
# 读取高斯基元
# ---------------------------------------------------------------------------

_DYN_OBJ_CACHE: "OrderedDict[str, Dict[int, Dict[str, np.ndarray]]]" = OrderedDict()
_DYN_OBJ_CACHE_MAX = 16


def load_dynamic_objects(ply_path: str) -> Dict[int, Dict[str, np.ndarray]]:
    """读取一帧动态 PLY，按 object_id 分组返回局部坐标高斯基元（带缓存）。"""
    key = os.path.abspath(str(ply_path))
    try:
        st = os.stat(key)
        cache_key = f"{key}:{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        cache_key = key
    hit = _DYN_OBJ_CACHE.get(cache_key)
    if hit is not None:
        _DYN_OBJ_CACHE.move_to_end(cache_key)
        return hit
    v = PlyData.read(ply_path)["vertex"]
    ids = np.asarray(v["object_id"]).astype(np.int64)
    means = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    scales = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float64)
    quats = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float64)
    opacity = np.asarray(v["opacity"]).astype(np.float64)
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for uid in np.unique(ids):
        if uid < 0:
            continue
        mask = ids == uid
        if not np.any(mask):
            continue
        out[int(uid)] = {
            "means": means[mask],
            "scales": scales[mask],
            "quats": quats[mask],
            "opacity": opacity[mask],
        }
    _DYN_OBJ_CACHE[cache_key] = out
    while len(_DYN_OBJ_CACHE) > _DYN_OBJ_CACHE_MAX:
        _DYN_OBJ_CACHE.popitem(last=False)
    return out


def _fibonacci_dirs(n: int = 26) -> np.ndarray:
    """球面上近似均匀的方向，用来把每个高斯中心膨胀成一个小球。"""
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


# ---------------------------------------------------------------------------
# 碰撞体
# ---------------------------------------------------------------------------

@dataclass
class Collider:
    """一个物体局部系的碰撞代理。"""
    mesh: trimesh.Trimesh
    track_id: Optional[int] = None
    raw_object_id: Optional[int] = None
    frame: Optional[int] = None
    method: str = "hull"
    quality: str = "ok"
    fallback_obb: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)
    _local_axes: Optional[Tuple[np.ndarray, np.ndarray]] = field(default=None, init=False, repr=False)
    voxel: Optional["VoxelGrid"] = None

    @property
    def vertices(self) -> np.ndarray:
        return np.asarray(self.mesh.vertices, dtype=np.float64)

    @property
    def faces(self) -> np.ndarray:
        return np.asarray(self.mesh.faces, dtype=np.int64)

    @property
    def volume(self) -> float:
        try:
            return float(abs(self.mesh.volume))
        except Exception:  # noqa: BLE001
            return 0.0

    def world_vertices(self, pose_world: np.ndarray) -> np.ndarray:
        pose = np.asarray(pose_world, dtype=np.float64)
        return self.vertices @ pose[:3, :3].T + pose[:3, 3]

    def local_axes(self) -> Tuple[np.ndarray, np.ndarray]:
        """缓存物体局部系的凸包面法线/边方向；SAT 不再每次重算。"""
        if self._local_axes is None:
            self._local_axes = _convex_axes(self.vertices, self.faces)
        return self._local_axes

    def world_axes(self, pose_world: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n, e = self.local_axes()
        R = np.asarray(pose_world, dtype=np.float64)[:3, :3]
        return n @ R.T, e @ R.T

    def support(self, direction: np.ndarray, pose_world: np.ndarray) -> np.ndarray:
        v = self.world_vertices(pose_world)
        return v[int(np.argmax(v @ direction))]

    def export(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.mesh.export(path)


def build_hull_collider(gs: Dict[str, np.ndarray],
                        opacity_min: float = 0.15,
                        pad_scale: float = 0.8,
                        pad_dirs: int = 26,
                        min_gaussians: int = 20,
                        obb_dims: Optional[Sequence[float]] = None) -> Optional[Collider]:
    """由单个物体的高斯基元生成 Minkowski 膨胀凸包。

    Parameters
    ----------
    gs : load_dynamic_objects() 里的单个物体
    opacity_min : 过滤低不透明度噪点
    pad_scale : 膨胀半径 = pad_scale * max(scale)
    obb_dims : 用于质量门控；如果凸包体积/包围盒明显小于 OBB，标为低质量并回退
    """
    means = np.asarray(gs["means"], dtype=np.float64)
    scales = np.asarray(gs["scales"], dtype=np.float64)
    opacity = np.asarray(gs["opacity"], dtype=np.float64)
    if means.shape[0] < 3:
        return None

    keep = np.isfinite(means).all(axis=1) & np.isfinite(scales).all(axis=1)
    keep &= opacity >= float(opacity_min)
    means, scales = means[keep], scales[keep]
    if means.shape[0] < 3:
        return None

    # 去掉极少数离群中心（例如远处误检的高斯）
    lo = np.percentile(means, 0.5, axis=0)
    hi = np.percentile(means, 99.5, axis=0)
    inside = np.all((means >= lo) & (means <= hi), axis=1)
    if inside.sum() >= 3:
        means, scales = means[inside], scales[inside]

    radii = np.max(np.abs(scales), axis=1) * float(pad_scale)
    # 防止单个异常大尺度高斯把整个碰撞体撑爆
    radii = np.clip(radii, 0.0, 0.35)
    dirs = _fibonacci_dirs(pad_dirs)
    # 每个高斯基元膨胀成小球；取所有球面采样点的凸包 ≈ 并集的保守凸包
    pts = means[:, None, :] + radii[:, None, None] * dirs[None, :, :]
    pts = pts.reshape(-1, 3)

    try:
        hull = ConvexHull(pts)
    except Exception:  # noqa: BLE001
        return None

    # ConvexHull 的 simplices 索引指向 pts；先保留全部点，再删除未引用点
    mesh = trimesh.Trimesh(vertices=pts, faces=hull.simplices, process=False)
    mesh.remove_unreferenced_vertices()
    mesh = _clean_mesh(mesh)
    if mesh is None or len(mesh.faces) < 4:
        return None

    quality = "ok"
    fallback = False
    meta = {
        "n_gaussians": int(means.shape[0]),
        "radius_median": float(np.median(radii)) if len(radii) else 0.0,
        "volume_m3": float(abs(mesh.volume)),
        "bbox": [float(v) for v in mesh.bounding_box.extents],
        "method": "hull",
    }
    if obb_dims is not None and len(obb_dims) == 3:
        obb_dims = np.asarray(obb_dims, dtype=np.float64)
        obb_vol = float(np.prod(obb_dims))
        hb = np.asarray(mesh.bounding_box.extents, dtype=np.float64)
        meta["obb_dims"] = [float(v) for v in obb_dims]
        meta["obb_volume_m3"] = obb_vol
        meta["volume_ratio_vs_obb"] = float(meta["volume_m3"] / max(obb_vol, 1e-9))
        # 高斯太稀疏时凸包可能只覆盖半辆车：体积/尺寸明显偏小就回退 OBB
        if (means.shape[0] < min_gaussians
                or meta["volume_m3"] < 0.25 * obb_vol
                or np.any(hb < 0.55 * obb_dims)):
            quality = "low"
            fallback = True
            meta["fallback_reason"] = "sparse_gaussians_or_undersized_hull"
    return Collider(mesh=mesh, method="hull", quality=quality,
                    fallback_obb=fallback, meta=meta)


@dataclass
class VoxelGrid:
    """物体局部系的实体占据栅格（用于点云/体素碰撞，而不是凸包 SAT）。"""
    occupancy: np.ndarray          # bool [nx, ny, nz]
    origin: np.ndarray             # 局部坐标中的体素原点
    spacing: float

    @property
    def shape(self) -> Tuple[int, int, int]:
        return tuple(int(v) for v in self.occupancy.shape)  # type: ignore[return-value]

    def contains(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points, dtype=np.float64)
        if p.size == 0:
            return np.zeros((0,), dtype=bool)
        idx = np.floor((p - self.origin) / max(self.spacing, 1e-9)).astype(np.int64)
        ok = np.all((idx >= 0) & (idx < np.asarray(self.shape)), axis=1)
        out = np.zeros(len(p), dtype=bool)
        if np.any(ok):
            q = idx[ok]
            out[ok] = self.occupancy[q[:, 0], q[:, 1], q[:, 2]]
        return out


def _voxel_grid_from_gaussians(gs: Dict[str, np.ndarray],
                               opacity_min: float = 0.12,
                               target_cells: int = 112,
                               pad_scale: float = 0.65) -> Optional[VoxelGrid]:
    import skimage.measure
    means = np.asarray(gs.get("means"), dtype=np.float64)
    scales = np.asarray(gs.get("scales"), dtype=np.float64)
    opacity = np.asarray(gs.get("opacity", np.ones(len(means))), dtype=np.float64)
    if means.ndim != 2 or len(means) < 12:
        return None
    keep = np.isfinite(means).all(1) & np.isfinite(scales).all(1)
    keep &= opacity >= float(opacity_min)
    means, scales = means[keep], scales[keep]
    if len(means) < 12:
        return None
    lo = np.percentile(means, 0.3, axis=0)
    hi = np.percentile(means, 99.7, axis=0)
    inside = np.all((means >= lo) & (means <= hi), axis=1)
    if inside.sum() >= 12:
        means, scales = means[inside], scales[inside]
    extent = np.maximum(hi - lo, 0.15)
    spacing = max(0.035, float(np.max(extent)) / float(max(32, target_cells)))
    # 留 1.5 个体素边界，marching cubes 才能封闭
    origin = lo - spacing * 1.5
    shape = np.ceil((extent + spacing * 3.0) / spacing).astype(int)
    shape = np.maximum(shape, 3)
    if np.prod(shape.astype(np.float64)) > 3_000_000:
        spacing *= float(np.prod(shape) / 3_000_000) ** (1.0 / 3.0) * 1.08
        shape = np.ceil((extent + spacing * 3.0) / spacing).astype(int)
        shape = np.maximum(shape, 3)
    vol = np.zeros(tuple(shape), dtype=bool)
    radii = np.max(np.abs(scales), axis=1) * float(pad_scale)
    radii = np.clip(radii, 0.0, 0.30)
    # 每个高斯中心落一个球；中心数通常 1k~8k，半径很小，逐点标记。
    nx, ny, nz = shape
    for c, r in zip(means, radii):
        rr = max(float(r), spacing * 0.7)
        k = int(np.ceil(rr / spacing))
        ci = np.floor((c - origin) / spacing).astype(np.int64)
        x0, y0, z0 = np.maximum(ci - k, 0)
        x1, y1, z1 = np.minimum(ci + k + 1, (nx, ny, nz))
        if x1 <= x0 or y1 <= y0 or z1 <= z0:
            continue
        gx, gy, gz = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1), np.arange(z0, z1), indexing='ij')
        center = origin + np.stack([gx + 0.5, gy + 0.5, gz + 0.5], axis=-1) * spacing
        d2 = np.sum((center - c) ** 2, axis=-1)
        vol[x0:x1, y0:y1, z0:z1] |= d2 <= rr * rr
    if vol.sum() < 32:
        return None
    # 只做轻量闭运算；大规模 fill_holes 对性能太差，内部空洞对碰撞影响可接受。
    vol = ndi.binary_closing(vol, structure=np.ones((3, 3, 3)), iterations=1)
    try:
        verts, faces, _, _ = skimage.measure.marching_cubes(
            vol.astype(np.float32), level=0.5, spacing=(spacing, spacing, spacing))
        verts = verts + origin
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh = _clean_mesh(mesh)
        if mesh is None or len(mesh.faces) < 8:
            return None
        return VoxelGrid(occupancy=vol, origin=origin, spacing=float(spacing))
    except Exception:  # noqa: BLE001
        return None


def build_voxel_collider(gs: Dict[str, np.ndarray],
                         opacity_min: float = 0.12,
                         target_cells: int = 112,
                         pad_scale: float = 0.65,
                         obb_dims: Optional[Sequence[float]] = None) -> Optional[Collider]:
    """点云体素化 + marching cubes 生成真实表面网格（含实体占据栅格）。

    与凸包不同，这个网格可以保留车头/车尾的凹形和轮廓；碰撞检测走 VoxelGrid
    内外测试，而不是对凹网格做错误的凸 SAT。
    """
    means = np.asarray(gs.get("means"), dtype=np.float64)
    if means.ndim != 2 or len(means) < 12:
        return None
    grid = _voxel_grid_from_gaussians(gs, opacity_min=opacity_min,
                                      target_cells=target_cells, pad_scale=pad_scale)
    if grid is None:
        return None
    # 用同一占据栅格的 marching cubes 表面重建 mesh；_voxel_grid_from_gaussians 内已建，
    # 这里重新取一次表面会浪费，因此让 builder 返回 mesh 更合适。保持简单：从 grid 重建。
    import skimage.measure
    try:
        verts, faces, _, _ = skimage.measure.marching_cubes(
            grid.occupancy.astype(np.float32), level=0.5,
            spacing=(grid.spacing, grid.spacing, grid.spacing))
        verts = verts + grid.origin
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh = _clean_mesh(mesh)
        if mesh is None:
            return None
    except Exception:  # noqa: BLE001
        return None
    quality = "ok"
    fallback = False
    meta = {
        "n_gaussians": int(len(means)),
        "method": "voxel",
        "voxel_spacing": float(grid.spacing),
        "voxel_shape": [int(v) for v in grid.shape],
        "volume_m3": float(abs(mesh.volume)),
        "bbox": [float(v) for v in mesh.bounding_box.extents],
    }
    if obb_dims is not None and len(obb_dims) == 3:
        obb_dims = np.asarray(obb_dims, dtype=np.float64)
        obb_vol = float(np.prod(obb_dims))
        hb = np.asarray(mesh.bounding_box.extents, dtype=np.float64)
        meta["obb_dims"] = [float(v) for v in obb_dims]
        meta["volume_ratio_vs_obb"] = float(meta["volume_m3"] / max(obb_vol, 1e-9))
        if np.any(hb < 0.45 * obb_dims) or meta["volume_m3"] < 0.12 * obb_vol:
            quality = "low"
            fallback = True
            meta["fallback_reason"] = "voxel_undersized"
    return Collider(mesh=mesh, method="voxel", quality=quality,
                    fallback_obb=fallback, meta=meta, voxel=grid)


def voxel_intersect(pose_a: np.ndarray, col_a: Collider,
                    pose_b: np.ndarray, col_b: Collider) -> bool:
    """两个体素碰撞体是否相交：把一方表面点变换到另一方局部，查实体占据。"""
    if col_a.voxel is None or col_b.voxel is None:
        return False
    va = col_a.world_vertices(pose_a)
    vb = col_b.world_vertices(pose_b)
    # 先用包围球粗筛，避免远处的点云查询。
    ca = np.asarray(pose_a, dtype=np.float64)[:3, 3]
    cb = np.asarray(pose_b, dtype=np.float64)[:3, 3]
    ra = float(np.max(col_a.mesh.bounding_box.extents)) * 0.75
    rb = float(np.max(col_b.mesh.bounding_box.extents)) * 0.75
    if float(np.linalg.norm(ca - cb)) > ra + rb + 0.05:
        return False
    # A 的表面点落到 B 的实体里，或反之。
    pa = np.asarray(pose_a, dtype=np.float64)
    pb = np.asarray(pose_b, dtype=np.float64)
    a_in_b = (va - pb[:3, 3]) @ pb[:3, :3]
    b_in_a = (vb - pa[:3, 3]) @ pa[:3, :3]
    if np.any(col_b.voxel.contains(a_in_b)):
        return True
    if np.any(col_a.voxel.contains(b_in_a)):
        return True
    return False


def _clean_mesh(mesh: Optional[trimesh.Trimesh]) -> Optional[trimesh.Trimesh]:
    if mesh is None or len(mesh.faces) == 0:
        return None
    try:
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.update_faces(mesh.unique_faces())
        mesh.remove_unreferenced_vertices()
        trimesh.repair.fix_normals(mesh, multibody=True)
        if not mesh.is_watertight:
            trimesh.repair.fill_holes(mesh)
            trimesh.repair.fix_normals(mesh, multibody=True)
    except Exception:  # noqa: BLE001
        return None
    return mesh


# ---------------------------------------------------------------------------
# 凸包 SAT
# ---------------------------------------------------------------------------

def _convex_axes(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """返回凸包的 (面法线, 边方向) —— 都在局部系、单位向量。"""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    # 每个三角面法线
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1)
    n = n[ln > 1e-12] / ln[ln > 1e-12, None]
    # 边方向（去重）
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    e = v[edges[:, 1]] - v[edges[:, 0]]
    le = np.linalg.norm(e, axis=1)
    e = e[le > 1e-9] / le[le > 1e-9, None]
    if len(e) > 1:
        _, uniq = np.unique(np.round(e, 6), axis=0, return_index=True)
        e = e[np.sort(uniq)]
    return n, e


def _dedup_axes(axes: Iterable[np.ndarray], max_axes: int = 256) -> np.ndarray:
    # 向量化去重：原来每个候选轴都与已保留轴逐个 Python 循环 dot，
    # 512 条轴约 13 万次 np.dot，单次 SAT 就几十毫秒；这里每次只做一次矩阵乘。
    out = np.empty((max_axes, 3), dtype=np.float64)
    count = 0
    for a in axes:
        a = np.asarray(a, dtype=np.float64)
        n = float(np.linalg.norm(a))
        if n < 1e-9:
            continue
        a = a / n
        # 方向相反视为同一轴
        if count and float(np.max(np.abs(out[:count] @ a))) > 0.9995:
            continue
        out[count] = a
        count += 1
        if count >= max_axes:
            break
    return out[:count].copy()


def convex_sat(pose_a: np.ndarray, col_a: Collider,
               pose_b: np.ndarray, col_b: Collider,
               max_edge_axes: int = 12) -> Tuple[bool, float, Optional[np.ndarray]]:
    """凸包 SAT。返回 (是否碰撞, 最小穿透深度, 把 B 推离 A 的单位轴)。

    面法线来自两个凸包；边叉积只取前 `max_edge_axes` 条边方向，控制最坏情况
    的轴数量。对汽车这类凸包（几十个面）精度足够，且比 OBB 更贴合外形。
    """
    va = col_a.world_vertices(pose_a)
    vb = col_b.world_vertices(pose_b)
    na, ea = col_a.world_axes(pose_a)
    nb, eb = col_b.world_axes(pose_b)
    axes: List[np.ndarray] = []
    axes.extend(na)
    axes.extend(nb)
    # 边叉积：两个凸包各取若干条边，避免 O(E^2) 爆炸
    ea = ea[:max_edge_axes] if len(ea) > max_edge_axes else ea
    eb = eb[:max_edge_axes] if len(eb) > max_edge_axes else eb
    for a in ea:
        for b in eb:
            c = np.cross(a, b)
            if np.linalg.norm(c) > 1e-6:
                axes.append(c)
    axes_arr = _dedup_axes(axes)
    if len(axes_arr) == 0:
        return False, 0.0, None

    best_depth = float("inf")
    best_axis = None
    for axis in axes_arr:
        pa = va @ axis
        pb = vb @ axis
        if pa.max() < pb.min() or pb.max() < pa.min():
            return False, 0.0, None
        depth = float(min(pa.max() - pb.min(), pb.max() - pa.min()))
        if depth < best_depth:
            best_depth = depth
            best_axis = axis
    if best_axis is None:
        return False, 0.0, None
    d = np.asarray(pose_b, dtype=np.float64)[:3, 3] - np.asarray(pose_a, dtype=np.float64)[:3, 3]
    if float(np.dot(d, best_axis)) < 0:
        best_axis = -best_axis
    return True, best_depth, best_axis


# ---------------------------------------------------------------------------
# 批量为场景生成碰撞体
# ---------------------------------------------------------------------------

def build_frame_colliders(scene_dir: str, frame_idx: int,
                          opacity_min: float = 0.15,
                          pad_scale: float = 0.8) -> Dict[int, Collider]:
    """为某一帧的所有原始物体生成凸包碰撞体，返回 raw_object_id -> Collider。"""
    dyn = os.path.join(scene_dir, "gaussians", f"frame_{frame_idx:04d}_dynamic.ply")
    meta_path = os.path.join(scene_dir, "dynamic_objects", f"frame_{frame_idx:04d}_objects.json")
    if not os.path.exists(dyn):
        return {}
    objects = load_dynamic_objects(dyn)
    meta = {}
    if os.path.exists(meta_path):
        for o in json.load(open(meta_path, "r")):
            meta[int(o.get("object_id"))] = o
    out: Dict[int, Collider] = {}
    for uid, gs in objects.items():
        dims = None
        if uid in meta:
            dims = meta[uid].get("dimensions")
        c = build_hull_collider(gs, opacity_min=opacity_min, pad_scale=pad_scale,
                                obb_dims=dims)
        if c is not None:
            c.raw_object_id = uid
            c.frame = frame_idx
            out[uid] = c
    return out


def save_frame_colliders(scene_dir: str, frame_idx: int,
                         out_dir: Optional[str] = None,
                         opacity_min: float = 0.15,
                         pad_scale: float = 0.8) -> Dict[str, Any]:
    """生成并保存某一帧的碰撞体，返回 index 字典。"""
    out_dir = out_dir or os.path.join(scene_dir, "colliders")
    os.makedirs(out_dir, exist_ok=True)
    colliders = build_frame_colliders(scene_dir, frame_idx, opacity_min, pad_scale)
    index = {"scene_dir": os.path.abspath(scene_dir), "frame": int(frame_idx),
             "method": "hull", "objects": {}}
    for uid, c in colliders.items():
        name = f"frame_{frame_idx:04d}_obj_{uid:04d}.glb"
        c.export(os.path.join(out_dir, name))
        index["objects"][str(uid)] = {
            "file": name,
            "raw_object_id": int(uid),
            "method": c.method,
            "quality": c.quality,
            "fallback_obb": bool(c.fallback_obb),
            "volume_m3": round(c.volume, 4),
            "bbox": [round(float(v), 4) for v in c.mesh.bounding_box.extents],
            "watertight": bool(c.mesh.is_watertight),
            **{k: v for k, v in c.meta.items() if k not in ("bbox",)},
        }
    with open(os.path.join(out_dir, f"index_{frame_idx:04d}.json"), "w") as f:
        json.dump(index, f, indent=2)
    # 同时维护一个总索引，便于前端/后端按帧查询
    global_path = os.path.join(out_dir, "index.json")
    global_idx = {"scene_dir": os.path.abspath(scene_dir), "method": "hull", "frames": {}}
    if os.path.exists(global_path):
        try:
            old = json.load(open(global_path, "r"))
            if isinstance(old.get("frames"), dict):
                global_idx = old
        except Exception:  # noqa: BLE001
            pass
    global_idx.setdefault("frames", {})[str(frame_idx)] = index
    with open(global_path, "w") as f:
        json.dump(global_idx, f, indent=2)
    return index


def load_colliders(scene_dir: str, frame_idx: int) -> Dict[int, Collider]:
    """从 colliders/index_XXXX.json 读取某一帧的碰撞体（没有就返回空）。"""
    path = os.path.join(scene_dir, "colliders", f"index_{frame_idx:04d}.json")
    if not os.path.exists(path):
        path = os.path.join(scene_dir, "colliders", "index.json")
    if not os.path.exists(path):
        return {}
    idx = json.load(open(path, "r"))
    if "frames" in idx:
        idx = (idx.get("frames") or {}).get(str(frame_idx)) or {}
    if int(idx.get("frame", -1)) != int(frame_idx):
        return {}
    out = {}
    for uid_s, info in (idx.get("objects") or {}).items():
        fp = os.path.join(scene_dir, "colliders", info["file"])
        if not os.path.exists(fp):
            continue
        mesh = trimesh.load(fp, force="mesh")
        out[int(uid_s)] = Collider(
            mesh=mesh, raw_object_id=int(uid_s), frame=frame_idx,
            method=info.get("method", "hull"),
            quality=info.get("quality", "ok"),
            fallback_obb=bool(info.get("fallback_obb", False)),
            meta=info,
        )
    return out


# ---------------------------------------------------------------------------
# 2.5D 逐物体碰撞体（快速窄相）
# ---------------------------------------------------------------------------
# 为什么不用 3D 凸包 SAT 做逐帧判定：实测两个真实车凸包单次 SAT 约 11ms，
# 相态分析一次要对几十对 × 几十帧做上千次，直接把服务卡死。
# 这里把每个物体压成「局部 XZ 凸多边形 + Y 区间 + 内部采样点」：
#   * 多边形保留车头/车尾/车身收窄，直接消掉 OBB 四个角的误报；
#   * Y 区间处理车顶/车底高度差；
#   * 2D SAT 单次约 0.02ms，且只在 OBB/包围球重叠后运行。
# 完整 3D 凸包/体素仍保留，用于可视化、天气遮挡和需要凹形的离线检查。

@dataclass
class FootprintCollider:
    """物体局部系的 2.5D 碰撞代理（x/z 为地面平面，y 为高度）。"""

    polygon: np.ndarray                  # (N,2) local x,z，逆时针
    y_min: float
    y_max: float
    samples: np.ndarray                  # (M,2) local x,z；多边形内部采样
    radius: float                        # 局部包围圆半径
    track_id: Optional[int] = None
    method: str = "hull2d"
    quality: str = "ok"
    dims: Optional[List[float]] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def height(self) -> float:
        return max(1e-6, float(self.y_max - self.y_min))

    @property
    def area(self) -> float:
        return _polygon_area(self.polygon)


def _polygon_area(poly: np.ndarray) -> float:
    p = np.asarray(poly, dtype=np.float64)
    if len(p) < 3:
        return 0.0
    x, z = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))))


def _ensure_ccw(poly: np.ndarray) -> np.ndarray:
    p = np.asarray(poly, dtype=np.float64)
    if len(p) < 3:
        return p
    area2 = float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
    return p if area2 >= 0.0 else p[::-1].copy()


def _dedup_polygon(poly: np.ndarray, tol: float = 1e-5) -> np.ndarray:
    p = np.asarray(poly, dtype=np.float64)
    if len(p) <= 1:
        return p
    out = [p[0]]
    for q in p[1:]:
        if np.linalg.norm(q - out[-1]) > tol:
            out.append(q)
    if len(out) > 2 and np.linalg.norm(out[0] - out[-1]) <= tol:
        out.pop()
    return np.asarray(out, dtype=np.float64)


def _rounded_box_polygon(width: float, length: float, radius: float) -> np.ndarray:
    """圆角矩形（shapely 可用时精确，否则退化成八边形）。"""
    w = max(0.05, float(width))
    l = max(0.05, float(length))
    r = max(0.0, min(float(radius), 0.49 * min(w, l)))
    try:
        from shapely.geometry import box
        inner = box(-w / 2.0 + r, -l / 2.0 + r, w / 2.0 - r, l / 2.0 - r)
        poly = inner.buffer(r, resolution=6)
        p = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
        return _ensure_ccw(_dedup_polygon(p))
    except Exception:  # noqa: BLE001
        # 八边形兜底：在四个角切掉 r
        ax, az = w / 2.0, l / 2.0
        k = min(r, ax * 0.7, az * 0.7)
        return _ensure_ccw(np.array([
            [-ax + k, -az], [ax - k, -az], [ax, -az + k], [ax, az - k],
            [ax - k, az], [-ax + k, az], [-ax, az - k], [-ax, -az + k],
        ], dtype=np.float64))


def _sample_convex_polygon(poly: np.ndarray, step: float = 0.3,
                           max_samples: int = 400) -> np.ndarray:
    """在多边形内部铺规则采样点（静态碰撞查询用）。"""
    p = np.asarray(poly, dtype=np.float64)
    if len(p) < 3:
        return p.copy()
    lo, hi = p.min(0), p.max(0)
    extent = np.maximum(hi - lo, 1e-3)
    s = float(max(0.16, min(float(step), max(0.16, float(np.min(extent)) / 4.0))))
    xs = np.arange(lo[0] + s * 0.5, hi[0] + 1e-9, s)
    zs = np.arange(lo[1] + s * 0.5, hi[1] + 1e-9, s)
    if len(xs) * len(zs) > max_samples * 4:
        # 小物体/超大物体时控制网格规模
        while len(xs) * len(zs) > max_samples * 4:
            s *= 1.3
            xs = np.arange(lo[0] + s * 0.5, hi[0] + 1e-9, s)
            zs = np.arange(lo[1] + s * 0.5, hi[1] + 1e-9, s)
    gx, gz = np.meshgrid(xs, zs, indexing="xy")
    pts = np.stack([gx.reshape(-1), gz.reshape(-1)], axis=1)
    try:
        from matplotlib.path import Path
        inside = Path(p).contains_points(pts)
        pts = pts[inside]
    except Exception:  # noqa: BLE001
        # 无 matplotlib 时只保留顶点/边中点/质心，仍可做粗查询
        pts = np.vstack([p, p.mean(0, keepdims=True), (p + np.roll(p, -1, axis=0)) * 0.5])
    pts = np.vstack([p, p.mean(0, keepdims=True), pts])
    # 去重
    if len(pts) > 1:
        pts = np.unique(np.round(pts, 5), axis=0)
    if len(pts) > max_samples:
        idx = np.linspace(0, len(pts) - 1, max_samples).astype(np.int64)
        pts = pts[idx]
    return pts


def _pad_polygon(poly: np.ndarray, pad: float) -> np.ndarray:
    if pad <= 0.0 or len(poly) < 3:
        return np.asarray(poly, dtype=np.float64)
    try:
        from shapely.geometry import Polygon
        p = Polygon(poly).buffer(float(pad), join_style=2)
        if p.is_empty:
            return np.asarray(poly, dtype=np.float64)
        return _ensure_ccw(np.asarray(p.exterior.coords, dtype=np.float64)[:-1])
    except Exception:  # noqa: BLE001
        c = np.asarray(poly, dtype=np.float64).mean(0)
        r = np.max(np.linalg.norm(np.asarray(poly) - c, axis=1))
        scale = 1.0 + float(pad) / max(r, 1e-6)
        return _ensure_ccw(c + (np.asarray(poly, dtype=np.float64) - c) * scale)


def footprint_from_dims(dims: Sequence[float], track_id: Optional[int] = None,
                        method: str = "rounded_box", quality: str = "low") -> FootprintCollider:
    """从 OBB 尺寸生成圆角矩形 footprint（兜底，但仍不是 OBB 的尖角）。"""
    d = [float(x) for x in list(dims)[:3]]
    while len(d) < 3:
        d.append(1.0)
    w, h, l = max(0.1, d[0]), max(0.1, d[1]), max(0.1, d[2])
    r = float(np.clip(min(w, l) * 0.18, 0.06, 0.35))
    poly = _rounded_box_polygon(w, l, r)
    samples = _sample_convex_polygon(poly, step=0.25)
    radius = float(np.max(np.linalg.norm(poly, axis=1)))
    return FootprintCollider(
        polygon=poly, y_min=-h / 2.0, y_max=h / 2.0, samples=samples, radius=radius,
        track_id=None if track_id is None else int(track_id), method=method, quality=quality,
        dims=[w, h, l],
    )


def footprint_from_points(points: np.ndarray, dims: Optional[Sequence[float]] = None,
                          opacity: Optional[np.ndarray] = None,
                          track_id: Optional[int] = None,
                          quality_hint: str = "ok",
                          pad: float = 0.08) -> FootprintCollider:
    """从局部系高斯中心生成 footprint。

    先用局部点云 XZ 的凸包保留车辆轮廓；如果点云太稀疏/覆盖不足，退回
    圆角矩形（仍比 OBB 的尖角更贴合）。Y 区间来自点云高度。
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        return footprint_from_dims(dims or [1.8, 1.5, 4.5], track_id=track_id)
    m = np.isfinite(pts).all(axis=1)
    if opacity is not None and np.isfinite(opacity).all():
        op = np.asarray(opacity, dtype=np.float64)
        m &= op >= 0.12
    pts = pts[m]
    if len(pts) < 12:
        return footprint_from_dims(dims or [1.8, 1.5, 4.5], track_id=track_id)

    # 去掉少量离群点（车顶反光/地面误归属）
    lo = np.percentile(pts[:, [0, 2]], 0.5, axis=0)
    hi = np.percentile(pts[:, [0, 2]], 99.5, axis=0)
    inside = np.all((pts[:, [0, 2]] >= lo) & (pts[:, [0, 2]] <= hi), axis=1)
    if inside.sum() >= 12:
        pts = pts[inside]
    ylo, yhi = np.percentile(pts[:, 1], [0.5, 99.5])
    y_min, y_max = float(ylo), float(yhi)

    poly = None
    try:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(pts[:, [0, 2]])
        poly = _ensure_ccw(_dedup_polygon(pts[hull.vertices][:, [0, 2]]))
    except Exception:  # noqa: BLE001
        poly = None

    if dims is not None and len(dims) >= 3:
        w, h, l = float(dims[0]), float(dims[1]), float(dims[2])
    else:
        w = float(max(0.1, np.ptp(pts[:, 0])))
        l = float(max(0.1, np.ptp(pts[:, 2])))
        h = float(max(0.1, y_max - y_min))
    dims3 = [max(0.1, w), max(0.1, h), max(0.1, l)]

    valid = poly is not None and len(poly) >= 3
    if valid:
        area = _polygon_area(poly)
        ext = np.maximum(poly.max(0) - poly.min(0), 1e-6)
        # 覆盖不足时圆角矩形兜底；否则用真实轮廓
        if (area < 0.30 * max(w * l, 1e-6)
                or ext[0] < 0.55 * w or ext[1] < 0.55 * l):
            valid = False
    if not valid:
        f = footprint_from_dims(dims3, track_id=track_id, method="rounded_box",
                                quality="low" if quality_hint == "ok" else quality_hint)
        # 高度仍用点云范围（比 dims 更真实）
        f.y_min, f.y_max = y_min, y_max
        f.meta = {"source": "rounded_box", "points": int(len(pts))}
        return f

    poly = _pad_polygon(poly, pad)
    samples = _sample_convex_polygon(poly, step=0.25)
    radius = float(np.max(np.linalg.norm(poly, axis=1)))
    return FootprintCollider(
        polygon=poly, y_min=y_min, y_max=y_max, samples=samples, radius=radius,
        track_id=None if track_id is None else int(track_id), method="hull2d",
        quality=quality_hint, dims=dims3,
        meta={"source": "gaussian_hull2d", "points": int(len(pts)),
              "area_m2": round(_polygon_area(poly), 4),
              "dims_area_m2": round(w * l, 4)},
    )


def world_footprint_polygon(pose: np.ndarray, fp: FootprintCollider,
                            margin: float = 0.0) -> np.ndarray:
    """局部 xz 多边形 -> 世界 xz 多边形（只取水平面）。"""
    p = np.asarray(fp.polygon, dtype=np.float64)
    pose = np.asarray(pose, dtype=np.float64)
    local = np.zeros((len(p), 3), dtype=np.float64)
    local[:, 0], local[:, 2] = p[:, 0], p[:, 1]
    world = local @ pose[:3, :3].T + pose[:3, 3]
    out = world[:, [0, 2]]
    if margin > 0.0 and len(out) >= 3:
        c = out.mean(0)
        r = float(np.max(np.linalg.norm(out - c, axis=1)))
        out = c + (out - c) * (1.0 + float(margin) / max(r, 1e-6))
    return out


def footprint_y_range(pose: np.ndarray, fp: FootprintCollider) -> Tuple[float, float]:
    """把局部 bbox 的 8 个角变换到世界，返回世界 Y 区间（DGGT 的 +Y 向下也适用）。"""
    p = np.asarray(fp.polygon, dtype=np.float64)
    lo, hi = p.min(0), p.max(0)
    corners = np.array([
        [lo[0], fp.y_min, lo[1]], [hi[0], fp.y_min, lo[1]],
        [hi[0], fp.y_min, hi[1]], [lo[0], fp.y_min, hi[1]],
        [lo[0], fp.y_max, lo[1]], [hi[0], fp.y_max, lo[1]],
        [hi[0], fp.y_max, hi[1]], [lo[0], fp.y_max, hi[1]],
    ], dtype=np.float64)
    pose = np.asarray(pose, dtype=np.float64)
    w = corners @ pose[:3, :3].T + pose[:3, 3]
    return float(w[:, 1].min()), float(w[:, 1].max())


def _poly_normals(poly: np.ndarray) -> np.ndarray:
    """凸多边形的边法线（单位向量，行向量）。"""
    p = np.asarray(poly, dtype=np.float64)
    e = np.roll(p, -1, axis=0) - p
    n = np.stack([e[:, 1], -e[:, 0]], axis=1)
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-9
    return n[ok] / ln[ok, None]


def _polygon_sat(pa: np.ndarray, pb: np.ndarray) -> Tuple[bool, float, Optional[np.ndarray]]:
    """2D 凸多边形 SAT；返回 (hit, 最小穿透, 把 B 推离 A 的 2D 单位轴)。

    向量化实现：一次矩阵乘同时投影所有候选轴，避免 40 条轴 × 每轴
    两次 min/max 的 Python 循环（原来约 0.9ms/次，现在约 0.1ms）。
    """
    if len(pa) < 3 or len(pb) < 3:
        return False, 0.0, None
    # AABB 粗筛
    if (pa[:, 0].max() < pb[:, 0].min() or pb[:, 0].max() < pa[:, 0].min()
            or pa[:, 1].max() < pb[:, 1].min() or pb[:, 1].max() < pa[:, 1].min()):
        return False, 0.0, None
    axes = np.vstack([_poly_normals(pa), _poly_normals(pb)])
    if len(axes) == 0:
        return False, 0.0, None
    # 去掉反向/重复轴（凸多边形 SAT 只需方向，不需要正负两份）。
    # 全部向量化：把无向轴映射到 [0, π) 后按角度排序，相邻角度太近的合并。
    ang = np.arctan2(axes[:, 1], axes[:, 0])
    neg = ang < 0.0
    axes[neg] *= -1.0
    ang[neg] += np.pi
    order = np.argsort(ang)
    axes, ang = axes[order], ang[order]
    keep = np.ones(len(axes), dtype=bool)
    if len(axes) > 1:
        keep[1:] = np.diff(ang) > 1e-4
        # 角度环绕：0 和 π 是同一个方向
        if (ang[0] + np.pi - ang[-1]) < 1e-4:
            keep[-1] = False
    axes = axes[keep]
    pa_p = pa @ axes.T          # (Na, M)
    pb_p = pb @ axes.T          # (Nb, M)
    a_min, a_max = pa_p.min(0), pa_p.max(0)
    b_min, b_max = pb_p.min(0), pb_p.max(0)
    sep = (a_max < b_min) | (b_max < a_min)
    if bool(np.any(sep)):
        return False, 0.0, None
    depths = np.minimum(a_max - b_min, b_max - a_min)
    k = int(np.argmin(depths))
    best_axis = np.asarray(axes[k], dtype=np.float64)
    best_depth = float(depths[k])
    d = np.asarray(pb.mean(0) - pa.mean(0), dtype=np.float64)
    if float(np.dot(d, best_axis)) < 0.0:
        best_axis = -best_axis
    return True, best_depth, best_axis


def footprint_sat(pose_a: np.ndarray, fp_a: FootprintCollider,
                  pose_b: np.ndarray, fp_b: FootprintCollider,
                  margin: float = 0.0) -> Tuple[bool, float, Optional[np.ndarray]]:
    """两个 2.5D footprint 的碰撞：水平多边形 SAT + 世界 Y 区间重叠。

    返回的轴是 3D 单位向量 `[ax, 0, az]`，可直接用于现有 `separating_axis`
    调用方的防穿模推开（只推水平方向）。
    """
    ca = np.asarray(pose_a, dtype=np.float64)[:3, 3]
    cb = np.asarray(pose_b, dtype=np.float64)[:3, 3]
    if float(np.linalg.norm(ca - cb)) > float(fp_a.radius + fp_b.radius + 0.6 + margin):
        return False, 0.0, None
    ya0, ya1 = footprint_y_range(pose_a, fp_a)
    yb0, yb1 = footprint_y_range(pose_b, fp_b)
    if ya1 < yb0 - margin or yb1 < ya0 - margin:
        return False, 0.0, None
    pa = world_footprint_polygon(pose_a, fp_a, margin=margin)
    pb = world_footprint_polygon(pose_b, fp_b, margin=margin)
    hit, depth, axis2 = _polygon_sat(pa, pb)
    if not hit or axis2 is None:
        return False, 0.0, None
    return True, float(depth), np.array([float(axis2[0]), 0.0, float(axis2[1])], dtype=np.float64)


# ---------------------------------------------------------------------------
# 静态环境：3D 占据栅格 + 地面高度场
# ---------------------------------------------------------------------------
# 从 <scene>/realtime/static_voxels.npz（0.25m 稀疏体素）构建 0.5m 稠密占据栅格。
# 这是“所有静态物体”的碰撞体积：建筑、树、墙、停着的车、路面以下的地形都在里面。
# 路面本身会从碰撞层移除（ground + 0.35m 以下），避免车停在地上就判撞；
# 同时保留 ground/top 高度图，供积水/积雪/雨滴遮挡使用。

_STATIC_BUILD_LOCK = threading.Lock()
_STATIC_MAP_CACHE: "OrderedDict[str, StaticCollisionMap]" = OrderedDict()
_STATIC_MAP_CACHE_MAX = 8


class StaticCollisionMap:
    """场景级静态碰撞世界（Y-up：x 右、y 上、z 前）。"""

    def __init__(self, origin: np.ndarray, cell: float, shape: Sequence[int],
                 occupancy: np.ndarray, ground: np.ndarray,
                 top: Optional[np.ndarray] = None, meta: Optional[Dict[str, Any]] = None):
        self.origin = np.asarray(origin, dtype=np.float64).reshape(3)
        self.cell = float(cell)
        self.shape = tuple(int(v) for v in shape)
        self.occupancy = np.asarray(occupancy, dtype=bool)
        self.ground = np.asarray(ground, dtype=np.float32)
        self.top = None if top is None else np.asarray(top, dtype=np.float32)
        self.meta = dict(meta or {})

    @property
    def bounds(self):
        return (self.origin,
                self.origin + np.asarray(self.shape, dtype=np.float64) * self.cell)

    @classmethod
    def load(cls, path: str) -> "StaticCollisionMap":
        d = np.load(path, allow_pickle=False)
        shape = tuple(int(v) for v in d["shape"])
        occ = np.unpackbits(np.asarray(d["occupancy"], dtype=np.uint8))
        occ = occ[:int(np.prod(shape))].reshape(shape, order="C").astype(bool)
        meta = {}
        jp = str(path).replace(".npz", ".json")
        if os.path.exists(jp):
            try:
                meta = json.load(open(jp, "r"))
            except Exception:  # noqa: BLE001
                meta = {}
        return cls(
            origin=d["origin"], cell=float(d["cell"]), shape=shape, occupancy=occ,
            ground=d["ground"], top=(d["top"] if "top" in d.files else None), meta=meta,
        )

    def ground_at(self, x: float, z: float) -> Optional[float]:
        """返回 Y-up 地面高度；超出 ROI 返回 None。"""
        ix = int(math.floor((float(x) - self.origin[0]) / max(self.cell, 1e-9)))
        iz = int(math.floor((float(z) - self.origin[2]) / max(self.cell, 1e-9)))
        if 0 <= ix < self.shape[0] and 0 <= iz < self.shape[2]:
            v = float(self.ground[ix, iz])
            return v if np.isfinite(v) else None
        return None

    def occupied(self, x: float, y_up: float, z: float) -> bool:
        ix = int(math.floor((float(x) - self.origin[0]) / max(self.cell, 1e-9)))
        iy = int(math.floor((float(y_up) - self.origin[1]) / max(self.cell, 1e-9)))
        iz = int(math.floor((float(z) - self.origin[2]) / max(self.cell, 1e-9)))
        if not (0 <= ix < self.shape[0] and 0 <= iy < self.shape[1] and 0 <= iz < self.shape[2]):
            return False
        return bool(self.occupancy[ix, iy, iz])

    def collides_footprint(self, pose: np.ndarray, fp: FootprintCollider,
                           margin: float = 0.0) -> Dict[str, Any]:
        """车辆/行人 footprint 是否与静态占据相交。

        对每个 footprint 采样点，检查它整段世界 Y 区间覆盖的体素列。
        不检查地面层（建图时已移除），所以停在路上不会判撞；建筑/树/墙会。
        """
        pose = np.asarray(pose, dtype=np.float64)
        # 世界 DGGT y-down -> 静态图 Y-up
        y0d, y1d = footprint_y_range(pose, fp)
        y0, y1 = sorted([-float(y0d), -float(y1d)])
        samples = np.asarray(fp.samples, dtype=np.float64)
        if len(samples) < 3:
            samples = np.asarray(fp.polygon, dtype=np.float64)
        local = np.zeros((len(samples), 3), dtype=np.float64)
        local[:, 0], local[:, 2] = samples[:, 0], samples[:, 1]
        world = local @ pose[:3, :3].T + pose[:3, 3]
        # margin：把 XZ 扩大到包围圆（保守），仅在需要“近碰”判定时用
        xs, zs = world[:, 0].copy(), world[:, 2].copy()
        if margin > 0:
            c = world[:, [0, 2]].mean(0)
            rr = np.linalg.norm(world[:, [0, 2]] - c, axis=1)
            k = (rr + margin) / np.maximum(rr, 1e-6)
            xs = c[0] + (xs - c[0]) * k
            zs = c[1] + (zs - c[1]) * k
        cell = self.cell
        ix = np.floor((xs - self.origin[0]) / cell).astype(np.int64)
        iz = np.floor((zs - self.origin[2]) / cell).astype(np.int64)
        valid = (ix >= 0) & (ix < self.shape[0]) & (iz >= 0) & (iz < self.shape[2])
        if not valid.any():
            return {"hit": False, "points": [], "y_range": [y0, y1], "checked": 0}
        iy0 = int(max(0, math.floor((y0 - self.origin[1]) / cell)))
        iy1 = int(min(self.shape[1] - 1, math.floor((y1 - self.origin[1]) / cell)))
        if iy1 < 0 or iy0 >= self.shape[1]:
            return {"hit": False, "points": [], "y_range": [y0, y1], "checked": 0}
        vx, vz = ix[valid], iz[valid]
        hit_mask = np.zeros(len(vx), dtype=bool)
        for iy in range(iy0, iy1 + 1):
            hit_mask |= self.occupancy[vx, iy, vz]
        if not hit_mask.any():
            return {"hit": False, "points": [], "y_range": [y0, y1], "checked": int(valid.sum())}
        hit_world = world[valid][hit_mask]
        pts = [[float(p[0]), float(p[1]), float(p[2])] for p in hit_world[:24]]
        return {"hit": True, "points": pts, "y_range": [y0, y1],
                "checked": int(valid.sum()), "num_hit_samples": int(hit_mask.sum())}


def _roi_from_world_json(scene_dir: str):
    p = os.path.join(scene_dir, "realtime", "world.json")
    if not os.path.exists(p):
        return None
    try:
        w = json.load(open(p, "r"))
        nx, nz = int(w["nx"]), int(w["nz"])
        heights = np.asarray(w["heights"], dtype=np.float32).reshape(nx, nz)
        return {
            "xmin": float(w["origin"][0]), "zmin": float(w["origin"][1]),
            "cell": float(w["cell"]), "nx": nx, "nz": nz,
            "ground": heights, "water_y": float(w.get("water_y", np.nan)),
            "ground_y": float(w.get("ground_y", np.nan)),
        }
    except Exception:  # noqa: BLE001
        return None


def build_static_collision_map(scene_dir: str, force: bool = False,
                               cell: float = 0.25) -> Optional[StaticCollisionMap]:
    """从 static_voxels.npz 构建/加载静态碰撞栅格，结果缓存到磁盘与内存。"""
    scene_dir = os.path.abspath(str(scene_dir))
    rt = os.path.join(scene_dir, "realtime")
    voxel_path = os.path.join(rt, "static_voxels.npz")
    out_npz = os.path.join(rt, "static_collision.npz")

    def _fresh(m: StaticCollisionMap) -> bool:
        # v3 = 0.25m + 去孤立噪点；v2 的旧文件自动重建。
        return (int(m.meta.get("version", 1)) >= 3 and float(m.cell) <= 0.2501)

    if not force and os.path.exists(out_npz):
        try:
            if (not os.path.exists(voxel_path)
                    or os.path.getmtime(out_npz) >= os.path.getmtime(voxel_path)):
                m0 = StaticCollisionMap.load(out_npz)
                if _fresh(m0):
                    return m0
        except Exception:  # noqa: BLE001
            pass
    if not os.path.exists(voxel_path):
        return None

    with _STATIC_BUILD_LOCK:
        if not force and os.path.exists(out_npz):
            try:
                m0 = StaticCollisionMap.load(out_npz)
                if _fresh(m0):
                    return m0
            except Exception:  # noqa: BLE001
                pass
        t0 = time.time()
        d = np.load(voxel_path, allow_pickle=False)
        origin = np.asarray(d["origin"], dtype=np.float64).reshape(3)
        spacing = float(d["spacing"])
        keys = np.asarray(d["keys"], dtype=np.float64)
        xyz = origin + (keys + 0.5) * spacing
        roi = _roi_from_world_json(scene_dir)
        if roi is not None:
            xmin, zmin = roi["xmin"], roi["zmin"]
            gcell = float(roi["cell"])
            nxh, nzh = int(roi["nx"]), int(roi["nz"])
            xmax, zmax = xmin + nxh * gcell, zmin + nzh * gcell
            # 0.25m 碰撞栅格；地面高度图从 0.5m 最近邻上采样
            cell = 0.25
            nx = int(round((xmax - xmin) / cell))
            nz = int(round((zmax - zmin) / cell))
            rep = max(1, int(round(gcell / cell)))
            g_small = np.asarray(roi["ground"], dtype=np.float32)
            ground2 = np.repeat(np.repeat(g_small, rep, axis=0), rep, axis=1)[:nx, :nz]
            in_roi = ((xyz[:, 0] >= xmin) & (xyz[:, 0] < xmax)
                      & (xyz[:, 2] >= zmin) & (xyz[:, 2] < zmax))
            xyz = xyz[in_roi]
        else:
            xmin, zmin = float(xyz[:, 0].min()) - 1.0, float(xyz[:, 2].min()) - 1.0
            nx = int(math.ceil((xyz[:, 0].max() - xmin) / cell)) + 1
            nz = int(math.ceil((xyz[:, 2].max() - zmin) / cell)) + 1
            ground2 = None
        if len(xyz) == 0:
            return None
        ymin = float(xyz[:, 1].min()) - 1.0
        ymax = float(xyz[:, 1].max()) + 1.0
        ny = int(math.ceil((ymax - ymin) / cell)) + 1
        ix = np.floor((xyz[:, 0] - xmin) / cell).astype(np.int64)
        iy = np.floor((xyz[:, 1] - ymin) / cell).astype(np.int64)
        iz = np.floor((xyz[:, 2] - zmin) / cell).astype(np.int64)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        ix, iy, iz = ix[ok], iy[ok], iz[ok]
        ys = xyz[ok, 1]

        # 地面：优先 world.json；缺失时用每列最低点
        if ground2 is None:
            flat = ix * nz + iz
            gmin = np.full(nx * nz, np.inf, dtype=np.float64)
            np.minimum.at(gmin, flat, ys)
            gmin[~np.isfinite(gmin)] = np.nan
            ground2 = gmin.reshape(nx, nz).astype(np.float32)
            # 最近邻填充
            try:
                import scipy.ndimage as _ndi
                bad = ~np.isfinite(ground2)
                if bad.any() and (~bad).any():
                    idx = _ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
                    ground2 = ground2[idx[0], idx[1]]
            except Exception:  # noqa: BLE001
                pass

        # 占用：先全部标记，再移除地面层（ground + 0.35m 以下）。
        # 不做 XZ 膨胀：0.25m 网格 + 0.25m 采样已足够；膨胀会把路边树枝/栏杆
        # 误扩进车体，造成新的静态碰撞误报。
        occ = np.zeros((nx, ny, nz), dtype=bool)
        gvals = ground2[ix, iz]
        keep = np.isfinite(gvals) & (ys > gvals + 0.35)
        keep |= ~np.isfinite(gvals)
        occ[ix[keep], iy[keep], iz[keep]] = True

        # 去掉孤立静态噪点：真实建筑/树/墙/杆在 3x3x3 邻域内至少有 3 个体素；
        # 单个漂浮高斯（反光/树叶/标注噪声）不应把车判成碰撞。
        try:
            import scipy.ndimage as _ndi
            _kernel = np.ones((3, 3, 3), dtype=np.uint8)
            _cnt = _ndi.convolve(occ.astype(np.uint8), _kernel, mode="constant", cval=0)
            occ &= _cnt >= 3
        except Exception:  # noqa: BLE001
            pass

        # 天气用 top 高度（Y-up）；含建筑/树顶
        flat_xz = ix * nz + iz
        tmax = np.full(nx * nz, -np.inf, dtype=np.float64)
        np.maximum.at(tmax, flat_xz, ys)
        tmax[~np.isfinite(tmax)] = np.nan
        top2 = tmax.reshape(nx, nz).astype(np.float32)

        packed = np.packbits(occ.reshape(-1).astype(np.uint8))
        np.savez_compressed(
            out_npz,
            origin=np.asarray([xmin, ymin, zmin], dtype=np.float32),
            cell=np.float32(cell),
            shape=np.asarray([nx, ny, nz], dtype=np.int32),
            occupancy=packed,
            ground=ground2,
            top=top2,
        )
        meta = {
            "version": 3,
            "method": "static_dense_occupancy",
            "source": os.path.relpath(voxel_path, scene_dir),
            "origin": [float(xmin), float(ymin), float(zmin)],
            "cell": float(cell),
            "shape": [int(nx), int(ny), int(nz)],
            "num_occupied": int(occ.sum()),
            "total_cells": int(occ.size),
            "ground_y_min": float(np.nanmin(ground2)) if np.isfinite(ground2).any() else None,
            "ground_y_max": float(np.nanmax(ground2)) if np.isfinite(ground2).any() else None,
            "water_y": (None if roi is None or not np.isfinite(roi.get("water_y", np.nan))
                        else float(roi["water_y"])),
            "elapsed_s": round(time.time() - t0, 3),
        }
        with open(out_npz.replace(".npz", ".json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        m = StaticCollisionMap(
            origin=np.asarray([xmin, ymin, zmin], dtype=np.float64), cell=cell,
            shape=(nx, ny, nz), occupancy=occ, ground=ground2, top=top2, meta=meta,
        )
        _STATIC_MAP_CACHE[out_npz] = m
        while len(_STATIC_MAP_CACHE) > _STATIC_MAP_CACHE_MAX:
            _STATIC_MAP_CACHE.popitem(last=False)
        return m


def load_static_collision_map(scene_dir: str) -> Optional[StaticCollisionMap]:
    scene_dir = os.path.abspath(str(scene_dir))
    path = os.path.join(scene_dir, "realtime", "static_collision.npz")
    if path in _STATIC_MAP_CACHE:
        m0 = _STATIC_MAP_CACHE[path]
        if int(m0.meta.get("version", 1)) >= 3 and float(m0.cell) <= 0.2501:
            _STATIC_MAP_CACHE.move_to_end(path)
            return m0
        _STATIC_MAP_CACHE.pop(path, None)
    try:
        m = build_static_collision_map(scene_dir)
    except Exception as e:  # noqa: BLE001
        print(f"[static-collision] 构建失败: {e}")
        return None
    if m is not None:
        _STATIC_MAP_CACHE[path] = m
    return m



# ---------------------------------------------------------------------------

class CollisionBackend:
    """把 OBB / 凸包统一到同一接口的示例。

    现有 `dggt/scene_edit/collision_physics.py` 的
    `check_collision(pose1, dims1, pose2, dims2)` 没有 track id，无法查 mesh。
    推荐做法：

    1. `TrackManager` 对每个 track 惰性加载 `colliders/track_XXXX.glb`，
       暴露 `get_collider(track_id)`；
    2. 在 `phase_zones._contact` / `corner_case._simulate_pursuit_collision` /
       `quality_report` 等已经知道 track_id 的调用点，把 `check_collision(...)`
       换成 `backend.check(track_a, pose_a, dims_a, track_b, pose_b, dims_b)`；
    3. 没有 mesh / quality=low / 距离还远时，直接走原 OBB SAT；
    4. 只有 OBB 已经重叠、且两个 track 都有高质量 mesh 时才做凸包 SAT
       （先粗后精，性能可控）。
    """

    def __init__(self, colliders: Optional[Dict[int, Collider]] = None):
        self.colliders = dict(colliders or {})

    def check(self, track_a: int, pose_a: np.ndarray, dims_a: Sequence[float],
              track_b: int, pose_b: np.ndarray, dims_b: Sequence[float]
              ) -> Tuple[bool, float, str]:
        from dggt.scene_edit.collision_physics import check_collision
        ca, cb = self.colliders.get(int(track_a)), self.colliders.get(int(track_b))
        if ca is None or cb is None or ca.fallback_obb or cb.fallback_obb:
            hit, depth = check_collision(pose_a, dims_a, pose_b, dims_b)
            return bool(hit), float(depth), "obb"
        hit, depth, _ = convex_sat(pose_a, ca, pose_b, cb)
        return bool(hit), float(depth), "mesh"
