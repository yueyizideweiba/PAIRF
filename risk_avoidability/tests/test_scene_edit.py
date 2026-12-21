# -*- coding: utf-8 -*-
"""01 参数化编辑（LevelX 轨迹级）：纯函数、不可变、编辑后可求解。"""
from __future__ import annotations

import math
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments import scene_edit as SE  # noqa: E402
from experiments.scene_contract import (MapData, OcclusionSpec, OnlineContext,  # noqa: E402
                                        TrackState)


def _ctx(n_frames=6):
    tracks = {}
    for tid, (x, speed) in ((1, (0.0, 2.0)), (2, (3.5, 1.0)), (3, (7.0, 0.0))):
        tracks[tid] = {}
        for f in range(n_frames):
            tracks[tid][f] = TrackState(
                track_id=tid, frame=f, timestamp=f / 10.0,
                position=(x, speed * f), velocity=(0.0, speed),
                acceleration=(0.0, 0.0), yaw=0.0,
                dimensions=(2.0, 1.6, 4.5), cls="vehicle")
    return OnlineContext(dataset="synthetic", recording_id=1, fps=10.0, ego_id=1,
                         frame=n_frames - 1, history_frames=tuple(range(n_frames)),
                         tracks=tracks, track_ids=(1, 2, 3), map=MapData(),
                         occlusion=OcclusionSpec(), provenance={"test": True})


class TestTrackEdit(unittest.TestCase):
    def test_delete_removes_track(self):
        ctx = _ctx()
        out = SE.apply_to_context(ctx, {"delete": [2]})
        self.assertNotIn(2, out.tracks)
        self.assertEqual(out.track_ids, (1, 3))
        self.assertIn(2, ctx.tracks)          # 入参不可变

    def test_speed_factor_scales_displacement(self):
        ctx = _ctx()
        out = SE.apply_to_context(ctx, {"speed": [{"id": 2, "factor": 2.0,
                                                   "start_frame": 0}]})
        tr = out.tracks[2]
        # 从 0 帧起按 2 倍推进：第 5 帧 z = 2 * (1.0 * 5) = 10
        self.assertAlmostEqual(tr[5].position[1], 10.0, places=6)
        self.assertAlmostEqual(tr[5].velocity[1], 2.0, places=6)
        # 原始上下文不变
        self.assertAlmostEqual(ctx.tracks[2][5].position[1], 5.0, places=6)

    def test_lateral_shift_moves_perpendicular(self):
        ctx = _ctx()
        out = SE.apply_to_context(ctx, {"lateral": [{"id": 3, "offset_m": 1.2,
                                                     "start_frame": 3}]})
        # yaw=0 → left=(cos0, -sin0)=(1,0)，横移沿 +x
        self.assertAlmostEqual(out.tracks[3][5].position[0], 7.0 + 1.2, places=6)
        self.assertAlmostEqual(out.tracks[3][5].position[1], 0.0, places=6)
        # 起始帧之前不动
        self.assertAlmostEqual(out.tracks[3][2].position[0], 7.0, places=6)

    def test_inject_adds_track_with_velocity(self):
        ctx = _ctx()
        out = SE.apply_to_context(ctx, {"inject": [{
            "track_id": 9, "frames": [3, 4, 5],
            "xy": [[10.0, 0.0], [10.0, 1.0], [10.0, 2.0]], "cls": "vehicle"}]})
        tr = out.tracks[9]
        self.assertEqual(sorted(tr), [3, 4, 5])
        self.assertAlmostEqual(tr[5].velocity[1], 10.0, places=6)   # 1 m / 0.1 s
        self.assertAlmostEqual(tr[5].yaw, 0.0, places=6)

    def test_validate_rejects_unknown_field_and_bad_inject(self):
        with self.assertRaises(ValueError):
            SE.validate_spec({"teleport": []})
        with self.assertRaises(ValueError):
            SE.validate_spec({"inject": [{"track_id": 1, "xy": [[0, 0]]}]})

    def test_summary_reports_track_count(self):
        ctx = _ctx()
        out = SE.apply_to_context(ctx, {"delete": [3]})
        s = SE.summarize(ctx, out)
        self.assertEqual(s["n_tracks_before"], 3)
        self.assertEqual(s["n_tracks_after"], 2)
        self.assertIsNotNone(s["min_gap_after_m"])
