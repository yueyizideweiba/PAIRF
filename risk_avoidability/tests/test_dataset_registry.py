# -*- coding: utf-8 -*-
"""Stage 1：路径解析优先级、预检、recording 列表、TrackManager 适配器。"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments import dataset_registry as reg  # noqa: E402
from experiments import track_manager_adapter as TMA  # noqa: E402
from experiments.scene_contract import (MapData, OcclusionSpec, SceneWindowError,  # noqa: E402
                                        validate_window)
from tests.fixtures import levelx_csv as FIX  # noqa: E402


class TestRegistry(unittest.TestCase):
    def test_precedence_override_env_config_default(self):
        cfg = {"data": {"roots": {"inD": "cfg/inD"}}}
        old = os.environ.get("AVF_DATA_IND")
        try:
            os.environ["AVF_DATA_IND"] = "env/inD"
            self.assertEqual(reg.resolve_data_dir("inD", cfg, "override/inD"),
                             os.path.join(reg.REPO_ROOT, "override/inD"))
            self.assertEqual(reg.resolve_data_dir("inD", cfg),
                             os.path.join(reg.REPO_ROOT, "env/inD"))
            os.environ.pop("AVF_DATA_IND")
            self.assertEqual(reg.resolve_data_dir("inD", cfg),
                             os.path.join(reg.REPO_ROOT, "cfg/inD"))
            self.assertEqual(reg.resolve_data_dir("inD"),
                             os.path.join(reg.REPO_ROOT, reg.DEFAULT_DIRS["inD"]))
        finally:
            if old is None:
                os.environ.pop("AVF_DATA_IND", None)
            else:
                os.environ["AVF_DATA_IND"] = old

    def test_unknown_dataset(self):
        with self.assertRaises(KeyError):
            reg.resolve_data_dir("nope")

    def test_list_recordings_and_preflight(self):
        td = tempfile.TemporaryDirectory()
        try:
            FIX.make_recording(td.name, "rounD", recording_id=3)
            FIX.make_recording(td.name, "rounD", recording_id=7)
            self.assertEqual(reg.list_recordings("rounD", td.name), [3, 7])
            info = reg.preflight_recording("rounD", 3, td.name)
            self.assertEqual(info.status, "ok")
            self.assertEqual(info.fps, 25.0)
            self.assertEqual(info.track_count, 2)
            self.assertEqual(info.num_frames, 10)
        finally:
            td.cleanup()

    def test_preflight_missing_dir(self):
        info = reg.preflight_recording("exiD", 1, "/nonexistent/path/xyz")
        self.assertEqual(info.status, "unavailable")
        self.assertIn("data_dir", info.missing)


class _FakeTM:
    """最小 TrackManager 替身：只实现契约适配器用到的方法。"""

    def __init__(self, n=8, fps=10.0, ego_start=0):
        self.fps = fps
        self.num_frames = n
        self.scene_path = None
        self.track_to_frames = {}
        self._poses = {1: {}, 2: {}}
        for f in range(n):
            self._poses[1][f] = self._pose(0.0, 2.0 * f)
            self._poses[2][f] = self._pose(3.5, 1.5 * f)
        self._dims = {1: [2.0, 1.6, 4.5], 2: [2.0, 1.6, 4.5]}
        for t in self._poses:
            self.track_to_frames[t] = {f: t for f in self._poses[t]}

    @staticmethod
    def _pose(x, z):
        m = np.eye(4)
        m[0, 3], m[2, 3] = float(x), float(z)
        return m

    def get_track_pose(self, tid, f):
        return self._poses.get(int(tid), {}).get(int(f))

    def get_track_dimensions(self, tid):
        return list(self._dims.get(int(tid), [2.0, 1.6, 4.5]))


class TestTrackManagerAdapter(unittest.TestCase):
    def test_same_contract(self):
        tm = _FakeTM()
        win = TMA.build_window(tm, ego_id=1, current_frame=4, history_frames=3,
                               future_frames=2)
        s = win.summary()
        self.assertEqual(s["dataset"], "track_manager")
        self.assertEqual(s["fps"], 10.0)
        self.assertEqual(tuple(win.track_ids), (1, 2))
        self.assertEqual(s["map_status"], "unavailable")
        self.assertEqual(validate_window(win), [])

    def test_velocity_and_yaw_follow_pose(self):
        tm = _FakeTM()
        win = TMA.build_window(tm, ego_id=1, current_frame=4, history_frames=2,
                               future_frames=2, map_data=MapData())
        st = win.history[1][4]
        self.assertAlmostEqual(st.velocity[1], 20.0, places=3)   # 2 m/帧 × 10 fps
        self.assertAlmostEqual(st.yaw, 0.0, places=6)

    def test_ego_missing(self):
        tm = _FakeTM()
        with self.assertRaises(SceneWindowError) as ctx:
            TMA.build_window(tm, ego_id=9, current_frame=4)
        self.assertEqual(ctx.exception.code, "ego_missing")

    def test_gt_masking_rejected_online(self):
        tm = _FakeTM()
        occ = OcclusionSpec(status="first_visible", first_visible={2: 3}, gt_masked=True)
        with self.assertRaises(SceneWindowError) as ctx:
            TMA.build_window(tm, ego_id=1, current_frame=4, occlusion=occ)
        self.assertEqual(ctx.exception.code, "gt_mask_online")


if __name__ == "__main__":
    unittest.main()

class TestCapabilityDeclarations(unittest.TestCase):
    def test_occlusion_first_visible_semantics(self):
        occ = OcclusionSpec(status="first_visible", first_visible={2: 3})
        self.assertFalse(occ.visible(2, 2))
        self.assertTrue(occ.visible(2, 3))
        self.assertTrue(occ.visible(1, 0))      # 未配置的轨迹视为始终可见

    def test_map_unavailable_is_explicit(self):
        m = MapData()
        self.assertEqual(m.status, "unavailable")
        self.assertIn("不编造", m.note)
        self.assertEqual(m.to_dict()["n_lanes"], 0)
