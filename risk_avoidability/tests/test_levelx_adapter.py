# -*- coding: utf-8 -*-
"""Stage 1：LevelX 四数据集适配器（坐标/朝向/尺寸/时间窗/错误语义）。"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments import dataset_registry as reg  # noqa: E402
from experiments import levelx_adapter as LA  # noqa: E402
from experiments import window_selector as WS  # noqa: E402
from experiments.scene_contract import (SCHEMA_VERSION, SceneWindowError, obb_corners,  # noqa: E402
                                        validate_window)
from tests.fixtures import levelx_csv as FIX  # noqa: E402

DATASETS = ("highD", "inD", "rounD", "exiD")


class TestAdapters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.paths = FIX.make_all(cls.td.name)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def _dir(self, ds):
        return self.paths[ds]["root"]

    def test_four_datasets_same_schema(self):
        for ds in DATASETS:
            win = LA.build_window(ds, 1, current_frame=4, ego_id=1,
                                  history_frames=3, future_frames=3,
                                  data_dir=self._dir(ds))
            s = win.summary()
            self.assertEqual(s["schema_version"], SCHEMA_VERSION, ds)
            self.assertEqual(s["dataset"], ds)
            self.assertEqual(s["fps"], 25.0, ds)
            self.assertEqual(tuple(win.track_ids), (1, 2), ds)
            self.assertEqual(s["map_status"], "unavailable", ds)
            self.assertEqual(validate_window(win), [])

    def test_track_ids_stable_within_recording(self):
        win = LA.build_window("inD", 1, current_frame=4, ego_id=1,
                              history_frames=3, future_frames=3, data_dir=self._dir("inD"))
        ids = set(win.track_ids)
        for t in ids:
            self.assertEqual(win.trajectory(t).track_id, t)

    def test_highd_legacy_dimensions(self):
        info = reg.preflight_recording("highD", 1, self._dir("highD"))
        self.assertIn(info.status, ("ok", "degraded"))
        self.assertEqual(info.provenance.get("format"), "highd_legacy")
        win = LA.build_window("highD", 1, current_frame=4, ego_id=1,
                              history_frames=2, future_frames=2, data_dir=self._dir("highD"))
        st = win.history[1][4]
        self.assertAlmostEqual(st.dimensions[0], 2.0)     # 宽
        self.assertAlmostEqual(st.dimensions[2], 4.5)     # highD 的 height 列 = 车长

    def test_new_format_detected(self):
        for ds in ("inD", "rounD", "exiD"):
            info = reg.preflight_recording(ds, 1, self._dir(ds))
            self.assertEqual(info.provenance.get("format"), "levelx_new", ds)

    def test_coordinates_are_world_xz(self):
        win = LA.build_window("inD", 1, current_frame=4, ego_id=1,
                              history_frames=3, future_frames=3, data_dir=self._dir("inD"))
        ego = win.history[1][4]
        self.assertAlmostEqual(ego.position[0], 0.0)
        self.assertAlmostEqual(ego.position[1], 10.0 * 4 / 25.0)   # 世界 z

    def test_yaw_from_velocity_then_heading_units(self):
        self.assertAlmostEqual(LA._yaw_for({"vx": 0.0, "vz": 10.0, "heading": None}), 0.0)
        self.assertAlmostEqual(LA._yaw_for({"vx": 1.0, "vz": 0.0, "heading": None}),
                               math.pi / 2)
        # 静止 + heading=90（度）→ 世界 +z → yaw 0
        self.assertAlmostEqual(LA._yaw_for({"vx": 0.0, "vz": 0.0, "heading": 90.0}), 0.0)
        # 静止 + heading=0（弧度=0）→ 世界 +x → yaw π/2
        self.assertAlmostEqual(LA._yaw_for({"vx": 0.0, "vz": 0.0, "heading": 0.0}),
                               math.pi / 2)

    def test_obb_corners_follow_dimensions(self):
        c = obb_corners((10.0, 20.0), 0.0, [2.0, 1.6, 4.5])
        xs = sorted(round(p[0], 3) for p in c)
        zs = sorted(round(p[1], 3) for p in c)
        self.assertEqual(xs, [9.0, 9.0, 11.0, 11.0])
        self.assertEqual(zs, [17.75, 17.75, 22.25, 22.25])

    def test_missing_frame_becomes_invalid(self):
        win = LA.build_window("inD", 1, current_frame=5, ego_id=1,
                              history_frames=3, future_frames=2, data_dir=self._dir("inD"))
        self.assertNotIn(5, win.history.get(2, {}))     # 第 5 帧故意缺失
        tr = win.trajectory(2)
        mask = tr.valid_mask([3, 4, 5])
        self.assertEqual(mask, [True, True, False])

    def test_history_future_strictly_separated(self):
        win = LA.build_window("inD", 1, current_frame=4, ego_id=1,
                              history_frames=3, future_frames=3, data_dir=self._dir("inD"))
        for tr in win.history.values():
            self.assertTrue(all(f <= 4 for f in tr))
        for tr in win.future_ground_truth.values():
            self.assertTrue(all(f > 4 for f in tr))
        ctx = win.online_context()
        self.assertFalse(hasattr(ctx, "future_ground_truth"))
        self.assertLessEqual(max(ctx.history_frames), 4)


class TestErrors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.paths = FIX.make_all(cls.td.name)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_missing_recording(self):
        with self.assertRaises(SceneWindowError) as ctx:
            LA.build_window("inD", 99, current_frame=3, ego_id=1,
                            data_dir=self.paths["inD"]["root"])
        self.assertEqual(ctx.exception.code, "recording_missing")

    def test_ego_missing(self):
        with self.assertRaises(SceneWindowError) as ctx:
            LA.build_window("inD", 1, current_frame=3, ego_id=7,
                            data_dir=self.paths["inD"]["root"])
        self.assertEqual(ctx.exception.code, "ego_missing")

    def test_insufficient_future(self):
        with self.assertRaises(SceneWindowError) as ctx:
            LA.build_window("inD", 1, current_frame=9, ego_id=1,
                            history_frames=3, future_frames=3,
                            data_dir=self.paths["inD"]["root"])
        self.assertEqual(ctx.exception.code, "insufficient_future")

    def test_ego_not_visible_at_current_frame(self):
        td = tempfile.TemporaryDirectory()
        try:
            FIX.make_recording(td.name, "inD", recording_id=1, ego_start=5)
            with self.assertRaises(SceneWindowError) as ctx:
                LA.build_window("inD", 1, current_frame=0, ego_id=1,
                                history_frames=2, future_frames=2, data_dir=td.name)
            self.assertIn(ctx.exception.code, ("ego_not_visible", "insufficient_future"))
        finally:
            td.cleanup()

    def test_empty_window_rejected(self):
        from experiments.scene_contract import SceneWindow, assert_valid
        win = SceneWindow(dataset="inD", recording_id=1, fps=25.0, ego_id=1,
                          start_frame=0, end_frame=0, future_frames=(1,),
                          history={}, future_ground_truth={}, track_ids=())
        with self.assertRaises(SceneWindowError) as ctx:
            assert_valid(win)
        self.assertEqual(ctx.exception.code, "invalid_window")
        self.assertIn("ego", str(ctx.exception))

    def test_preflight_reports_missing_files(self):
        info = reg.preflight_recording("inD", 42, self.paths["inD"]["root"])
        self.assertEqual(info.status, "unavailable")
        self.assertIn("tracks", info.missing)
        self.assertTrue(info.reasons)


class TestSelector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.paths = FIX.make_all(cls.td.name)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_auto_select_is_explainable_and_online_safe(self):
        rec = LA.read_recording("inD", self.paths["inD"]["root"], 1)
        sel = WS.auto_select(rec, n_windows=2, win_len=10, radius_m=80.0, min_others=1,
                             history_frames=4, future_frames=3)
        self.assertTrue(sel)
        for s in sel:
            self.assertEqual(s["uses_future_for"], ["availability"])
            self.assertIn("ego 可见", s["reason"])
            self.assertTrue(s["others"])

    def test_explicit_select_rejects_invisible_ego(self):
        rec = LA.read_recording("inD", self.paths["inD"]["root"], 1)
        with self.assertRaises(SceneWindowError):
            WS.select_explicit(rec, ego_id=1, current_frame=99)


if __name__ == "__main__":
    unittest.main()


class TestLaneMapApproximation(unittest.TestCase):
    def test_lane_center_from_lat_offset(self):
        raw = {
            1: {0: {"x": 0.0, "z": 0.0, "vx": 0.0, "vz": 0.0, "heading": 90.0,
                    "lane_id": "L1", "lat_offset": 1.0, "lane_width": 3.5},
                1: {"x": 0.0, "z": 1.0, "vx": 0.0, "vz": 0.0, "heading": 90.0,
                    "lane_id": "L1", "lat_offset": 1.0, "lane_width": 3.5}},
            2: {0: {"x": 0.0, "z": 0.0, "vx": 0.0, "vz": 0.0, "heading": 90.0,
                    "lane_id": "L1", "lat_offset": 0.8, "lane_width": 3.5}},
        }
        lanes = LA._lane_map(raw, "deg")
        self.assertEqual(len(lanes), 1)
        self.assertEqual(lanes[0]["lane_id"], "L1")
        self.assertEqual(lanes[0]["width_m"], 3.5)
        # ego 在车道中心右侧 1 m，中心 x = pos - offset*left = -1
        self.assertAlmostEqual(lanes[0]["centerline"][0][0], -0.9, places=2)
