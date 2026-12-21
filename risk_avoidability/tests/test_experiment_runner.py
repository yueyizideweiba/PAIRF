# -*- coding: utf-8 -*-
"""Stage 7：统一实验运行器 / 指标 / 后台任务。"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments import jobs as JOBS  # noqa: E402
from experiments import metrics as MT  # noqa: E402
from experiments.schemas import DatasetSpec, MethodSpec, RunConfig  # noqa: E402
from experiments.runner import ExperimentRunner, ExperimentError  # noqa: E402
from tests.fixtures import levelx_csv as LC  # noqa: E402


def _rows():
    return [
        {"dataset": "highD", "window_id": "a", "method": "cv", "status": "ok",
         "risk_label": "risk", "collision": True, "phase": "safe",
         "prediction": {"ade": 0.5, "fde": 1.0, "miss": False, "coverage": 0.9,
                        "p_unknown": 0.1, "mass_error": 1e-9},
         "risk": {"p_hit0": 0.3, "a_c": 0.2, "a_e": 0.4},
         "lrp": {"criterion": 10, "criterion_status": "ok", "gt": 11,
                 "gt_status": "ok", "forecast": 9, "forecast_status": "ok",
                 "executable": 8, "executable_status": "ok"},
         "control": {"max_jerk": 4.0, "max_decel": 6.0, "friction_p95": 0.7,
                     "min_gap": 1.2, "aeb": True, "asm": False, "rollback": False,
                     "collision": True},
         "timing_ms": {"predict_ms": 2.0, "solve_ms": 5.0, "total_ms": 8.0}},
        {"dataset": "highD", "window_id": "b", "method": "cv", "status": "ok",
         "risk_label": "no_risk", "collision": False, "phase": "safe",
         "prediction": {"ade": 0.3, "fde": 0.6, "miss": False, "coverage": 0.95,
                        "p_unknown": 0.0, "mass_error": 0.0},
         "risk": {"p_hit0": 0.0, "a_c": 1.0, "a_e": 1.0},
         "lrp": {"criterion": None, "criterion_status": "censored", "gt": None,
                 "gt_status": "censored", "forecast": None,
                 "forecast_status": "abstain", "executable": None,
                 "executable_status": "censored"},
         "control": {"max_jerk": 1.0, "max_decel": 2.0, "friction_p95": 0.3,
                     "min_gap": 8.0, "aeb": False, "asm": False, "rollback": False,
                     "collision": False},
         "timing_ms": {"predict_ms": 1.0, "solve_ms": 2.0, "total_ms": 4.0}},
    ]


class TestMetrics(unittest.TestCase):
    def test_mass_conservation_raises(self):
        MT.check_mass_conservation([0.5, 0.4], 0.1)
        with self.assertRaises(MT.MetricError):
            MT.check_mass_conservation([0.5, 0.3], 0.4)

    def test_prediction_summary(self):
        s = MT.prediction_summary(_rows())
        self.assertTrue(s["available"])
        self.assertEqual(s["n"], 2)
        self.assertAlmostEqual(s["ade"]["mean"], 0.4, places=6)
        self.assertEqual(s["miss_rate"]["n"], 2)

    def test_risk_summary_denominators(self):
        s = MT.risk_summary(_rows())
        self.assertEqual(s["n_risk"], 1)
        self.assertEqual(s["n_no_risk"], 1)
        self.assertEqual(s["avoidance_success"]["n"], 1)
        self.assertEqual(s["avoidance_success"]["rate"], 0.0)   # collision=True
        self.assertEqual(s["safe_passage"]["rate"], 1.0)
        self.assertEqual(s["false_negative"]["n"], 1)

    def test_no_risk_samples_do_not_count_as_avoidance(self):
        rows = [r for r in _rows() if r["risk_label"] == "no_risk"]
        s = MT.risk_summary(rows)
        self.assertIsNone(s["avoidance_success"])
        self.assertIn("no_risk_samples", s["avoidance_success_reason"])
        self.assertIsNotNone(s["safe_passage"])

    def test_lrp_views_separate(self):
        s = MT.lrp_summary(_rows())
        self.assertEqual(s["views"]["criterion"]["mae_vs_gt"], 1.0)
        self.assertEqual(s["views"]["forecast"]["mae_vs_gt"], 2.0)
        self.assertEqual(s["views"]["executable"]["mae_vs_gt"], 3.0)
        self.assertEqual(s["views"]["forecast"]["abstain_or_null"], 1)
        self.assertIn("不混合", s["note"])

    def test_control_and_efficiency(self):
        c = MT.control_summary(_rows())
        self.assertEqual(c["n"], 2)
        self.assertEqual(c["aeb_trigger_rate"]["n"], 2)
        e = MT.efficiency_summary(_rows())
        self.assertEqual(e["total_ms"]["sum"], 12.0)

    def test_censored_not_counted_in_lrp_error(self):
        rows = [r for r in _rows() if r["risk_label"] == "no_risk"]
        s = MT.lrp_summary(rows)
        self.assertEqual(s["views"]["criterion"]["n_err"] if "n_err" in s["views"]["criterion"]
                         else 0, 0)


def _make_datasets(tmp: str, n_frames: int = 170) -> dict:
    out = {}
    for ds in ("highD", "inD", "rounD", "exiD"):
        root = os.path.join(tmp, ds)
        LC.make_recording(root, ds, recording_id=1, n_frames=n_frames,
                          missing=n_frames + 5)
        out[ds] = root
    return out


def _cfg(dirs, out_dir, methods=None, frames=1, start=40, resume=False,
         epsilon=0.05, datasets=None):
    datasets = datasets or list(dirs)
    return RunConfig(
        datasets=[DatasetSpec(name=d, data_dir=dirs[d], recordings=[1]) for d in datasets],
        methods=methods or [MethodSpec(name="cv", kind="baseline", predictor="cv"),
                            MethodSpec(name="ttc", kind="baseline", predictor="ttc")],
        out_dir=out_dir, start_frame=start, max_windows_per_recording=frames,
        history_frames=20, horizon_s=3.0, dt_pred=0.2, epsilon=epsilon,
        samples_per_mode=1, ego="auto", seed=0, resume=resume)


class TestRunnerSynthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="avf7-")
        cls.dirs = _make_datasets(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_four_dataset_single_window_smoke(self):
        out = os.path.join(self.tmp, "run1")
        cfg = _cfg(self.dirs, out)
        res = ExperimentRunner(cfg).run()
        self.assertEqual(res["status"], "succeeded")
        self.assertEqual(res["n_windows"], 4)
        self.assertEqual(set(res["report"]["datasets"]), {"highD", "inD", "rounD", "exiD"})
        for f in ("manifest.json", "config.json", "env.json", "metrics.json",
                  "summary.csv"):
            self.assertTrue(os.path.isfile(os.path.join(res["run_dir"], f)), f)
        rows = [json.load(open(os.path.join(res["run_dir"], "windows", x)))
                for x in os.listdir(os.path.join(res["run_dir"], "windows"))]
        self.assertTrue(all(r["status"] in ("ok", "unavailable") for r in rows))
        self.assertEqual(len(rows), 8)   # 4 windows × 2 methods
        for ds, block in res["report"]["datasets"].items():
            self.assertIn("methods", block)
            self.assertIn("cv", block["methods"])

    def test_reproducible_same_seed(self):
        a = ExperimentRunner(_cfg(self.dirs, os.path.join(self.tmp, "rA"))).run()
        b = ExperimentRunner(_cfg(self.dirs, os.path.join(self.tmp, "rB"))).run()
        self.assertEqual(a["replay_hash"], b["replay_hash"])
        self.assertEqual(a["report"]["datasets"]["highD"]["methods"]["cv"]["prediction"],
                         b["report"]["datasets"]["highD"]["methods"]["cv"]["prediction"])

    def test_resume_skips_completed(self):
        out = os.path.join(self.tmp, "resume")
        cfg = _cfg(self.dirs, out, frames=2)
        r1 = ExperimentRunner(cfg).run()
        self.assertEqual(r1["n_windows"], 8)
        m1 = os.path.getmtime(os.path.join(r1["run_dir"], "metrics.json"))
        time.sleep(0.05)
        cfg2 = _cfg(self.dirs, out, frames=2, resume=True)
        r2 = ExperimentRunner(cfg2).run()
        self.assertEqual(r2["status"], "succeeded")
        self.assertEqual(r2["replay_hash"], r1["replay_hash"])
        self.assertGreaterEqual(os.path.getmtime(os.path.join(r2["run_dir"], "metrics.json")), m1)

    def test_config_change_uses_new_fingerprint_dir(self):
        out = os.path.join(self.tmp, "cfgchange")
        a = ExperimentRunner(_cfg(self.dirs, out, datasets=["highD"])).run()
        b = ExperimentRunner(_cfg(self.dirs, out, datasets=["highD"], epsilon=0.02)).run()
        self.assertNotEqual(a["fingerprint"], b["fingerprint"])
        self.assertNotEqual(a["run_dir"], b["run_dir"])
        self.assertTrue(os.path.isdir(a["run_dir"]) and os.path.isdir(b["run_dir"]))

    def test_missing_data_fails_explicitly(self):
        out = os.path.join(self.tmp, "missing")
        cfg = RunConfig(datasets=[DatasetSpec(name="highD", data_dir="/nonexistent/path",
                                              recordings=[1])],
                        methods=[MethodSpec(name="cv", kind="baseline", predictor="cv")],
                        out_dir=out, start_frame=40, max_windows_per_recording=1,
                        history_frames=20, horizon_s=3.0)
        res = ExperimentRunner(cfg).run()
        self.assertEqual(res["status"], "failed")
        self.assertTrue(any("no_windows_planned" in (e.get("error") or "")
                            for e in res["errors"]))
        self.assertTrue(os.path.isfile(os.path.join(res["run_dir"], "manifest.json")))

    def test_checkpoint_missing_is_unavailable_not_fake(self):
        out = os.path.join(self.tmp, "ckpt")
        cfg = _cfg(self.dirs, out, datasets=["highD"],
                   methods=[MethodSpec(name="main", kind="main",
                                       predictor="gnn_multimodal",
                                       checkpoint=None)])
        res = ExperimentRunner(cfg).run()
        self.assertEqual(res["status"], "succeeded")
        self.assertFalse(res["report"]["datasets"]["highD"]["methods"]["main"]["prediction"]["available"])


class _FakeRunner:
    def __init__(self, cfg, log_fn=None, cancel_fn=None, progress_fn=None):
        self.cfg = cfg
        self.log = log_fn or (lambda m: None)
        self.cancel_fn = cancel_fn or (lambda: False)
        self.progress = progress_fn or (lambda d, t, s: None)
        self.run_dir = os.path.join(cfg.out_dir, "fp-fake")
        os.makedirs(self.run_dir, exist_ok=True)
        self.run_dir_job = self.run_dir

    def run(self):
        class S:
            dataset, recording_id, frame = "highD", 1, 40
        for i in range(3):
            if self.cancel_fn():
                from experiments.runner import Cancelled
                raise Cancelled()
            self.log("step %d" % i)
            self.progress(i + 1, 3, S())
            time.sleep(0.05)
        self.log("done")
        return {"status": "succeeded", "run_dir": self.run_dir, "fingerprint": "fake",
                "n_windows": 3, "n_completed": 3, "elapsed_s": 0.2, "errors": [],
                "replay_hash": "fakehash"}


class _FailingRunner(_FakeRunner):
    def run(self):
        raise RuntimeError("boom")


class TestJobs(unittest.TestCase):
    def _cfg(self, out):
        return RunConfig(datasets=[DatasetSpec(name="highD", recordings=[1])],
                         methods=[MethodSpec(name="cv", kind="baseline", predictor="cv")],
                         out_dir=out, start_frame=40, max_windows_per_recording=1,
                         history_frames=20, horizon_s=3.0)

    def _wait(self, mgr, jid, states=("succeeded", "failed", "cancelled"), timeout=5.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            j = mgr.get(jid)
            if j and j["status"] in states:
                return j
            time.sleep(0.02)
        return mgr.get(jid)

    def test_success_and_disk_state(self):
        tmp = tempfile.mkdtemp()
        mgr = JOBS.JobManager(max_workers=1, runner_factory=_FakeRunner)
        j = mgr.submit(self._cfg(tmp))
        self.assertIn(j["status"], ("queued", "running"))
        done = self._wait(mgr, j["id"])
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(done["progress"]["done"], 3)
        self.assertTrue(os.path.isfile(os.path.join(tmp, "fp-fake", "job.json")))
        with open(os.path.join(tmp, "fp-fake", "job.json"), encoding="utf-8") as fh:
            disk = json.load(fh)
        self.assertEqual(disk["status"], "succeeded")

    def test_failure(self):
        tmp = tempfile.mkdtemp()
        mgr = JOBS.JobManager(max_workers=1, runner_factory=_FailingRunner)
        j = mgr.submit(self._cfg(tmp))
        done = self._wait(mgr, j["id"])
        self.assertEqual(done["status"], "failed")
        self.assertIn("boom", done["error"])

    def test_cancel_at_safe_boundary(self):
        tmp = tempfile.mkdtemp()
        mgr = JOBS.JobManager(max_workers=1, runner_factory=_FakeRunner)
        j = mgr.submit(self._cfg(tmp))
        time.sleep(0.01)
        mgr.cancel(j["id"])
        done = self._wait(mgr, j["id"])
        self.assertEqual(done["status"], "cancelled")
        self.assertTrue(done["cancel_requested"])

    def test_unknown_job(self):
        mgr = JOBS.JobManager(max_workers=1, runner_factory=_FakeRunner)
        self.assertIsNone(mgr.get("nope"))


class TestValidation(unittest.TestCase):
    def test_no_unknown_cannot_be_production(self):
        cfg = RunConfig(datasets=[DatasetSpec(name="highD")],
                        methods=[MethodSpec(name="x", kind="ablation",
                                            predictor="gnn_multimodal",
                                            ablation="no_unknown")],
                        out_dir="x", start_frame=40, max_windows_per_recording=1,
                        history_frames=20, horizon_s=3.0)
        self.assertEqual(cfg.validate(), [])
        cfg.methods[0].kind = "main"
        self.assertTrue(any("no_unknown" in e for e in cfg.validate()))


if __name__ == "__main__":
    unittest.main()


class TestMetricGrouping(unittest.TestCase):
    def test_aggregate_groups_by_dataset_and_method(self):
        rows = _rows()
        rows[0]["method"] = "main"
        rows[1]["method"] = "cv"
        rep = MT.aggregate(rows)
        block = rep["datasets"]["highD"]
        self.assertEqual(set(block["methods"]), {"main", "cv"})
        self.assertEqual(block["methods"]["main"]["risk"]["n_risk"], 1)
        self.assertEqual(block["methods"]["cv"]["risk"]["n_risk"], 0)
        self.assertEqual(rep["overall"]["main"]["risk"]["n_risk"], 1)
        self.assertEqual(rep["overall"]["cv"]["risk"]["n_risk"], 0)
        # 同一窗口不因换了方法而被重复当成两个独立场景
        self.assertEqual(block["n_windows"], 2)

    def test_open_loop_has_no_avoidance_success(self):
        rows = _rows()
        rows[0].pop("control", None)
        s = MT.risk_summary(rows)
        self.assertIsNone(s["avoidance_success"])
        self.assertIn("open_loop_no_control", s["avoidance_success_reason"])
        self.assertEqual(s["gt_no_collision_rate"]["n"], 1)


class TestParticipantPredictionWiring(unittest.TestCase):
    def test_cv_window_has_participant_predictions(self):
        tmp = tempfile.mkdtemp(prefix="avf-pred-")
        try:
            dirs = _make_datasets(tmp)
            res = ExperimentRunner(_cfg(dirs, os.path.join(tmp, "run"),
                                        datasets=["highD"])).run()
            wdir = os.path.join(res["run_dir"], "windows")
            rows = [json.load(open(os.path.join(wdir, x))) for x in os.listdir(wdir)]
            cv = [r for r in rows if r["method"] == "cv"][0]
            self.assertEqual(cv["status"], "ok")
            self.assertGreaterEqual(cv["risk"].get("participant_count", 0), 1)
            self.assertNotEqual(cv["phase"], "occurrence")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestTemporalSequence(unittest.TestCase):
    def test_sequence_wcs_tai_and_criterion_lrp(self):
        tmp = tempfile.mkdtemp(prefix="avf-tseq-")
        try:
            cfg = RunConfig(
                datasets=[DatasetSpec(name="highD", data_dir="/nonexistent", recordings=[1])],
                methods=[MethodSpec(name="cv", kind="baseline", predictor="cv")],
                out_dir=tmp, start_frame=10, max_windows_per_recording=5)
            runner = ExperimentRunner(cfg)
            rows = []
            for f, ph, ac, ae in ((10, "warning", 1.0, 1.0), (11, "warning", 0.9, 1.0),
                                  (12, "danger", 0.7, 1.0), (13, "danger", 0.5, 1.0),
                                  (14, "occurrence", 0.1, 0.4)):
                rows.append({"dataset": "highD", "method": "cv", "recording_id": 1,
                             "window_id": "w%d" % f, "frame": f, "phase": ph,
                             "risk": {"p_hit0": 0.9, "a_c": ac, "a_e": ae,
                                      "fps": 25.0, "t_react": 0.7, "epsilon": 0.05},
                             "lrp": {}})
            out = runner._temporal_sequences(rows)
            self.assertEqual(len(out), 1)
            t = out["highD/cv/r1"]
            self.assertAlmostEqual(t["wcs"], 5.625, places=3)
            self.assertAlmostEqual(t["tai"], 4.0 / 25.0 / 0.7, places=4)
            self.assertEqual(t["criterion_lrp"], 13)
            self.assertFalse(t["sparse"])
            self.assertEqual(rows[-1]["lrp"]["criterion"], 13)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestUnknownPolicy(unittest.TestCase):
    """r_u 的 calibrated 口径要么有证据，要么显式退回上界，不能静默乐观。"""

    def _cfg(self, **kw):
        return RunConfig(datasets=[DatasetSpec(name="inD", recordings=[0])],
                         methods=[MethodSpec(name="cv", predictor="cv")],
                         out_dir=os.path.join(tempfile.gettempdir(), "avf-cfg-x"), **kw)

    def test_calibrated_requires_evidence_path(self):
        errs = self._cfg(unknown_policy="calibrated").validate()
        self.assertTrue(any("unknown_evidence" in e for e in errs))

    def test_bad_policy_rejected(self):
        self.assertTrue(any("unknown_policy" in e
                            for e in self._cfg(unknown_policy="whatever").validate()))

    def test_runner_falls_back_when_evidence_missing_or_insufficient(self):
        cfg = self._cfg(unknown_policy="calibrated", unknown_evidence="/no/such.json")
        r = ExperimentRunner(cfg)
        kw = r._unknown_kwargs()
        self.assertEqual(kw["unknown_policy"], "upper_bound")
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "ev.json")
            with open(p, "w", encoding="utf-8") as fh:
                json.dump({"version": "x", "status": "insufficient",
                           "scale_by_kind": {}}, fh)
            cfg2 = self._cfg(unknown_policy="calibrated", unknown_evidence=p)
            kw2 = ExperimentRunner(cfg2)._unknown_kwargs()
            self.assertEqual(kw2["unknown_policy"], "upper_bound")
            with open(p, "w", encoding="utf-8") as fh:
                json.dump({"version": "x", "status": "ok",
                           "scale_by_kind": {"brake": 0.5}}, fh)
            kw3 = ExperimentRunner(cfg2)._unknown_kwargs()
            self.assertEqual(kw3["unknown_policy"], "calibrated")
            self.assertEqual(kw3["unknown_evidence"]["scale_by_kind"]["brake"], 0.5)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestRowEgoId(unittest.TestCase):
    """ego_id=0 是合法值：旧写法 `... or -1` 会让 inD r0 的 KG 序列整段跳过。"""

    def test_zero_is_kept(self):
        from experiments.runner import row_ego_id
        self.assertEqual(row_ego_id({"bev": {"ego_id": 0}}), 0)

    def test_missing_is_minus_one(self):
        from experiments.runner import row_ego_id
        self.assertEqual(row_ego_id({"bev": {}}), -1)
        self.assertEqual(row_ego_id({}), -1)

    def test_nonzero(self):
        from experiments.runner import row_ego_id
        self.assertEqual(row_ego_id({"bev": {"ego_id": 7}}), 7)


class TestConfidenceAndQuantileCaliber(unittest.TestCase):
    """图上口径 vs 实现口径都要可见，不能悄悄换定义。"""

    def test_confidence_exposes_both_formulas(self):
        from experiments.runner import confidence_view
        out = confidence_view(0.8, 0.25, source="physical_lrp_probability")
        self.assertAlmostEqual(out["value"], 0.8 * 0.75, places=6)      # 执行置信度
        self.assertAlmostEqual(out["figure_value"], 0.8 * 0.25, places=6)  # 图上口径
        self.assertEqual(out["formula"], "confidence = 预测概率 × (1 − 附着利用率)")
        self.assertIn("figure_formula", out)

    def test_confidence_without_friction(self):
        from experiments.runner import confidence_view
        out = confidence_view(0.6, None)
        self.assertAlmostEqual(out["value"], 0.6, places=6)
        self.assertIsNone(out["figure_value"])
        self.assertEqual(out["status"], "no_friction_measure")

    def test_lrp_forecast_marks_quantile_source(self):
        from experiments.outputs import lrp as LRPM
        fc = LRPM._as_forecast({"t_lrp_p10": 10.0, "t_lrp_p50": 12.0,
                                "t_lrp_p90": 15.0, "abstain": False})
        self.assertEqual(fc["quantile_source"], "param_sensitivity")
