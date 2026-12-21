# -*- coding: utf-8 -*-
"""Stage 0：统一配置的加载、校验与 legacy 开关。"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))

import avf_config as C  # noqa: E402


class TestDefaults(unittest.TestCase):
    def test_default_is_valid_and_legacy(self):
        cfg = C.load_config()
        self.assertEqual(cfg["schema_version"], C.SCHEMA_VERSION)
        self.assertEqual(cfg["risk_model_version"], C.RISK_MODEL_LEGACY)
        self.assertEqual(C.validate_config(cfg), [])

    def test_groups_present(self):
        cfg = C.default_config()
        for g in ("data", "model", "calibration", "solver", "kg", "mpc", "experiment", "compat"):
            self.assertIn(g, cfg)

    def test_hash_is_stable_and_sensitive(self):
        a = C.default_config()
        b = copy.deepcopy(a)
        self.assertEqual(C.config_hash(a), C.config_hash(b))
        b["solver"]["epsilon"] = 0.1
        self.assertNotEqual(C.config_hash(a), C.config_hash(b))


class TestInvalid(unittest.TestCase):
    def _load(self, **over):
        return C.load_config(overrides=over)

    def test_unknown_risk_model_version(self):
        with self.assertRaises(C.ConfigError) as ctx:
            self._load(risk_model_version="v3_magic")
        self.assertTrue(any("risk_model_version" in e for e in ctx.exception.errors))

    def test_epsilon_out_of_range(self):
        cfg = C.default_config()
        cfg["solver"]["epsilon"] = 1.5
        errs = C.validate_config(cfg)
        self.assertTrue(any("solver.epsilon" in e for e in errs))

    def test_comfort_gt_emergency(self):
        cfg = C.default_config()
        cfg["solver"]["a_comfort_mps2"] = 9.0
        cfg["solver"]["a_emergency_mps2"] = 8.0
        self.assertTrue(any("a_comfort" in e for e in C.validate_config(cfg)))

    def test_unknown_key_rejected(self):
        cfg = C.default_config()
        cfg["solver"]["made_up_knob"] = 1
        self.assertTrue(any("made_up_knob" in e for e in C.validate_config(cfg)))

    def test_split_overlap_rejected(self):
        cfg = C.default_config()
        cfg["data"]["split"] = {"train": ["a", "b"], "val": ["b"], "test": []}
        self.assertTrue(any("重叠" in e for e in C.validate_config(cfg)))

    def test_v2_requires_test_split(self):
        cfg = C.default_config()
        cfg["risk_model_version"] = C.RISK_MODEL_V2
        errs = C.validate_config(cfg)
        self.assertTrue(any("split.test" in e for e in errs))
        cfg["data"]["split"] = {"train": ["a"], "val": ["b"], "test": ["c"]}
        self.assertEqual(C.validate_config(cfg), [])

    def test_v2_requires_unknown_branch_and_bound(self):
        cfg = C.default_config()
        cfg["risk_model_version"] = C.RISK_MODEL_V2
        cfg["data"]["split"] = {"train": ["a"], "val": ["b"], "test": ["c"]}
        cfg["model"]["use_unknown_branch"] = False
        self.assertTrue(any("use_unknown_branch" in e for e in C.validate_config(cfg)))
        cfg["model"]["use_unknown_branch"] = True
        cfg["solver"]["r_u_model"] = "zero"
        self.assertTrue(any("r_u_model" in e for e in C.validate_config(cfg)))

    def test_calibration_must_not_use_test(self):
        cfg = C.default_config()
        cfg["calibration"]["calibration_split"] = "test"
        self.assertTrue(any("校准不得使用 test" in e for e in C.validate_config(cfg)))

    def test_missing_checkpoint_rejected(self):
        cfg = C.default_config()
        cfg["model"]["checkpoint"] = "no/such/file.pt"
        self.assertTrue(any("model.checkpoint" in e for e in C.validate_config(cfg)))

    def test_load_invalid_file_raises_with_all_errors(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "bad.json")
            with open(p, "w", encoding="utf-8") as fh:
                json.dump({"risk_model_version": "nope", "solver": {"epsilon": -1}}, fh)
            with self.assertRaises(C.ConfigError) as ctx:
                C.load_config(p)
            self.assertGreaterEqual(len(ctx.exception.errors), 2)


class TestRoundTrip(unittest.TestCase):
    def test_save_load_roundtrip_and_no_override_flag(self):
        cfg = C.default_config()
        cfg["risk_model_version"] = C.RISK_MODEL_V2
        cfg["data"]["split"] = {"train": ["a"], "val": ["b"], "test": ["c"]}
        with tempfile.TemporaryDirectory() as td:
            p = C.save_config(cfg, os.path.join(td, "cfg.json"))
            back = C.load_config(p)
        self.assertEqual(back["risk_model_version"], C.RISK_MODEL_V2)
        self.assertEqual(C.config_hash(back), C.config_hash(cfg))
        # 旧开关默认仍在：本阶段不改变任何数值行为
        self.assertFalse(back["model"].get("legacy_override_missing", False))

    def test_resolved_paths_are_absolute(self):
        cfg = C.default_config()
        paths = C.resolved_paths(cfg)
        for k, v in paths.items():
            if v:
                self.assertTrue(os.path.isabs(v), k)


if __name__ == "__main__":
    unittest.main()

class TestLegacySwitch(unittest.TestCase):
    """legacy 兼容开关：配置 → phase_zones params 的映射必须显式、可测。"""

    def test_legacy_maps_to_legacy_mode(self):
        cfg = C.load_config()
        p = C.phase_params_for(cfg)
        self.assertTrue(p["legacy_mode"])
        self.assertAlmostEqual(p["residual_risk_eps"], cfg["solver"]["epsilon"])

    def test_v2_maps_to_v2_path_and_keeps_posterior_off_by_default(self):
        cfg = C.load_config(overrides={
            "risk_model_version": C.RISK_MODEL_V2,
            "data": {"split": {"train": ["a"], "val": ["b"], "test": ["c"]}},
        })
        p = C.phase_params_for(cfg)
        self.assertFalse(p["legacy_mode"])
        self.assertFalse(p["use_mode_posterior"])

    def test_mapping_does_not_mutate_config(self):
        cfg = C.load_config()
        before = C.config_hash(cfg)
        C.phase_params_for(cfg)
        self.assertEqual(C.config_hash(cfg), before)
