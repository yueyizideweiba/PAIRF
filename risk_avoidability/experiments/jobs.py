# -*- coding: utf-8 -*-
"""后台实验任务（Stage 7）：queued/running/succeeded/failed/cancelling/cancelled。

* 线程池执行，不阻塞 FastAPI event loop；
* 取消只在**窗口边界**生效（cancel_requested → runner 抛 Cancelled）；
* 状态与磁盘 `job-<id>.json` 同步；
* 同一 out_dir 的不同配置写到不同 `fp-<hash>/`，不会互相覆盖。
"""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from .schemas import RunConfig
from .runner import Cancelled, ExperimentError, ExperimentRunner

JOBS_VERSION = "experiment-jobs/1.0.0"
STATES = ("queued", "running", "succeeded", "failed", "cancelling", "cancelled")


class JobManager:
    def __init__(self, max_workers: int = 1,
                 runner_factory: Optional[Callable[..., Any]] = None,
                 log_limit: int = 800):
        self.max_workers = max(1, int(max_workers))
        self._pool = ThreadPoolExecutor(max_workers=self.max_workers,
                                        thread_name_prefix="exp-run")
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()   # _append/_persist 会在持锁路径内重入
        self._runner_factory = runner_factory or ExperimentRunner
        self._log_limit = int(log_limit)

    # ---------------------------------------------------------------- api
    def submit(self, cfg: RunConfig) -> Dict[str, Any]:
        errs = cfg.validate()
        if errs:
            raise ExperimentError("; ".join(errs))
        jid = "job-" + uuid.uuid4().hex[:10]
        job = {"id": jid, "schema_version": JOBS_VERSION, "status": "queued",
               "created_at": time.time(), "started_at": None, "finished_at": None,
               "progress": {"dataset": None, "recording": None, "window": None,
                            "done": 0, "total": None},
               "log": [], "error": None, "out_dir": cfg.out_dir,
               "run_dir": None, "fingerprint": cfg.fingerprint(),
               "cancel_requested": False, "config": cfg.to_dict()}
        with self._lock:
            self._jobs[jid] = job
        self._pool.submit(self._execute, jid, cfg)
        return self.get(jid)

    def _append(self, jid: str, msg: str) -> None:
        with self._lock:
            j = self._jobs.get(jid)
            if j is None:
                return
            j["log"].append({"t": round(time.time(), 3), "msg": str(msg)[:2000]})
            if len(j["log"]) > self._log_limit:
                j["log"] = j["log"][-self._log_limit:]

    def _execute(self, jid: str, cfg: RunConfig) -> None:
        with self._lock:
            j = self._jobs[jid]
            j["status"] = "running"
            j["started_at"] = time.time()
        self._persist(jid)
        try:
            runner = self._runner_factory(
                cfg, log_fn=lambda m: self._append(jid, m),
                cancel_fn=lambda: bool(self._jobs[jid]["cancel_requested"]),
                progress_fn=lambda done, total, spec: self._progress(jid, done, total, spec))
            with self._lock:
                self._jobs[jid]["run_dir"] = runner.run_dir
            self._persist(jid)
            res = runner.run()
            with self._lock:
                j = self._jobs[jid]
                if res.get("status") == "cancelled":
                    j["status"] = "cancelled"
                elif res.get("status") == "failed" or (res.get("errors") or []):
                    # 逐窗口失败也不能报 succeeded；错误在 job 与 manifest 中同时可见。
                    j["status"] = "failed"
                else:
                    j["status"] = "succeeded"
                j["result"] = {k: res.get(k) for k in
                               ("status", "run_dir", "fingerprint", "n_windows",
                                "n_completed", "elapsed_s", "replay_hash")}
                j["errors"] = res.get("errors") or []
                if j["status"] == "failed":
                    j["error"] = ("run_failed：%s" % (j["errors"][0].get("error")
                                                     if j["errors"] else "no_windows"))
                j["finished_at"] = time.time()
        except Cancelled:
            with self._lock:
                self._jobs[jid].update({"status": "cancelled",
                                        "finished_at": time.time()})
            self._append(jid, "cancelled at safe window boundary")
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._jobs[jid].update({"status": "failed", "error": repr(exc),
                                        "traceback": traceback.format_exc()[-3000:],
                                        "finished_at": time.time()})
            self._append(jid, "failed: %r" % (exc,))
        self._persist(jid)

    def _progress(self, jid: str, done: int, total: int, spec) -> None:
        with self._lock:
            j = self._jobs.get(jid)
            if j is None:
                return
            j["progress"] = {"dataset": spec.dataset, "recording": spec.recording_id,
                             "window": spec.frame, "done": int(done),
                             "total": int(total)}
        self._persist(jid)

    def _persist(self, jid: str) -> None:
        with self._lock:
            j = self._jobs.get(jid)
            if j is None:
                return
            j = json.loads(json.dumps(j, ensure_ascii=False, default=str))
        base = j.get("run_dir") or j.get("out_dir") or "output/experiments"
        try:
            os.makedirs(base, exist_ok=True)
            with open(os.path.join(base, "%s.json" % jid), "w", encoding="utf-8") as fh:
                json.dump(j, fh, ensure_ascii=False, indent=2, allow_nan=False)
            if j.get("run_dir"):
                with open(os.path.join(j["run_dir"], "job.json"), "w",
                          encoding="utf-8") as fh:
                    json.dump(j, fh, ensure_ascii=False, indent=2, allow_nan=False)
        except Exception:  # noqa: BLE001
            pass

    def get(self, jid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            j = self._jobs.get(jid)
            return None if j is None else json.loads(json.dumps(j, ensure_ascii=False,
                                                                default=str))

    def list(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda x: -x["created_at"])
        out = []
        for j in items[:int(limit)]:
            out.append({"id": j["id"], "status": j["status"],
                        "progress": j["progress"], "created_at": j["created_at"],
                        "finished_at": j["finished_at"], "error": j.get("error"),
                        "fingerprint": j.get("fingerprint")})
        return out

    def cancel(self, jid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            j = self._jobs.get(jid)
            if j is None:
                return None
            if j["status"] in ("queued", "running"):
                j["status"] = "cancelling"
                j["cancel_requested"] = True
                self._append(jid, "cancel requested（安全窗口边界生效）")
        self._persist(jid)
        return self.get(jid)

    def log_text(self, jid: str, tail: int = 200) -> str:
        j = self.get(jid)
        if j is None:
            return ""
        return "\n".join(x["msg"] for x in j["log"][-int(tail):])


_manager: Optional[JobManager] = None


def manager() -> JobManager:
    global _manager
    if _manager is None:
        _manager = JobManager(max_workers=int(os.environ.get("AVF_EXP_WORKERS", "1")))
    return _manager
