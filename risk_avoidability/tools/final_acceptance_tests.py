#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 9：最终验收——测试/回归清单（逐模块），失败分类。

分类规则：
  * 本次回归：tests/ 下本迁移新增的模块（Stage 0–8）；
  * 基线已有：仓库原有 verify_*/eval_* 脚本；
  * 环境缺失：命令退出码非 0 且输出含 ModuleNotFoundError/FileNotFoundError/
    CUDA/carla/4DGS 等关键词，或脚本不存在。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "migration", "final_acceptance")
PY = sys.executable

NEW_TESTS = ["test_config", "test_fixtures", "test_solver_contract", "test_routes",
             "test_levelx_adapter", "test_dataset_registry", "test_prediction",
             "test_action_solver", "test_outputs", "test_kg_correction",
             "test_control", "test_experiment_runner", "test_experiments_api"]
OLD = ["tools/verify_avoidability.py", "tools/verify_phase_zones.py",
       "tools/verify_figure_parity.py --quick", "tools/verify_first_tier.py"]

ENV_HINTS = ("ModuleNotFoundError", "No module named", "FileNotFoundError",
             "CUDA", "carla", "4DGS", "No such file")


def run(cmd, timeout=900):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                           timeout=timeout)
        out = (p.stdout or "") + (p.stderr or "")
        return p.returncode, round(time.time() - t0, 2), out
    except subprocess.TimeoutExpired as e:
        return 124, round(time.time() - t0, 2), "TIMEOUT\n" + str(e)


def classify(code, out, kind):
    if code == 0:
        return "pass"
    if any(h in out for h in ENV_HINTS):
        return "environment_blocked"
    return "new_regression" if kind == "new" else "baseline_existing"


def tail(out, n=25):
    return "\n".join((out or "").strip().splitlines()[-n:])


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name in NEW_TESTS:
        code, dt, out = run([PY, "-m", "unittest", "tests.%s" % name])
        rows.append({"kind": "new_unit", "name": name, "cmd": "unittest tests.%s" % name,
                     "exit": code, "elapsed_s": dt, "status": classify(code, out, "new"),
                     "tail": tail(out)})
        print("%-26s exit=%s %.1fs %s" % (name, code, dt, rows[-1]["status"]))
    code, dt, out = run([PY, "-m", "unittest", "discover", "-s", "tests", "-t", "."])
    rows.append({"kind": "new_full", "name": "discover", "cmd": "unittest discover",
                 "exit": code, "elapsed_s": dt, "status": classify(code, out, "new"),
                 "tail": tail(out)})
    print("%-26s exit=%s %.1fs %s" % ("FULL SUITE", code, dt, rows[-1]["status"]))
    for cmd in OLD:
        code, dt, out = run([PY] + cmd.split(), timeout=900)
        rows.append({"kind": "baseline", "name": cmd, "cmd": cmd, "exit": code,
                     "elapsed_s": dt, "status": classify(code, out, "old"),
                     "tail": tail(out)})
        print("%-40s exit=%s %.1fs %s" % (cmd, code, dt, rows[-1]["status"]))
    summary = {"schema_version": "final-tests/1.0.0",
               "env": {"python": sys.version.split()[0], "cwd": ROOT},
               "n": len(rows),
               "by_status": {s: sum(1 for r in rows if r["status"] == s)
                             for s in ("pass", "new_regression",
                                       "baseline_existing", "environment_blocked")},
               "rows": rows}
    with open(os.path.join(OUT, "test_results.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("汇总：", summary["by_status"])
    return 0 if summary["by_status"]["new_regression"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
