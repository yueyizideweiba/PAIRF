"""用真实窗口跑一遍 PredictorQTP，确认检查点能被下游契约接受。

历史长度由检查点 signature["history"] 自带（见 predictor_qtp 的 max_hist），
这里窗口按 20 帧建，兼容 12 帧的旧检查点（旧的取不到 20 帧也没关系，
max_hist 只是上限）。
"""
import os
import sys

ROOT = r"D:\risk_avoidability"
D = os.path.join(ROOT, "highD_inD_exiD_rounD")
os.environ.setdefault("AVF_DATA_IND", os.path.join(D, "inD-dataset", "data"))
os.environ.setdefault("AVF_DATA_ROUND", os.path.join(D, "rounD-dataset", "data"))
os.environ.setdefault("AVF_DATA_HIGHD", os.path.join(D, "highD-dataset", "highD-dataset-v1.0", "data"))
os.environ.setdefault("AVF_DATA_EXID", os.path.join(D, "exiD-dataset", "data"))
os.environ.setdefault("RISK_REPO_ROOT", ROOT)
sys.path.insert(0, ROOT)

import avf_config as C                                    # noqa: E402
from experiments import levelx_adapter as LA              # noqa: E402
from experiments.prediction.predictor_qtp import PredictorQTP  # noqa: E402

cfg = C.load_config()
ckpts = sys.argv[1:] or [os.path.join(ROOT, "runs", "models", "qtp_hi_d128_k8_e160.pt")]
rec = LA.read_recording("inD", os.environ["AVF_DATA_IND"], 0)
FRAME = 120
ego = None
for tid, tr in rec["tracks"].items():
    if FRAME in tr and all((FRAME + k) in tr for k in range(1, 76)):
        ego = int(tid)
        break
print("ego candidate:", ego)
win = LA.build_window("inD", 0, current_frame=FRAME, ego_id=ego, history_frames=20,
                      future_frames=75, config=cfg,
                      data_dir=os.environ["AVF_DATA_IND"])
ctx = win.online_context()
print("window: dataset=inD rec=0 ego=%s frame=%s fps=%s" % (win.ego_id, win.end_frame, win.fps))
for p in ckpts:
    pred = PredictorQTP(p, horizon_s=3.0, dt=0.2)
    pb = pred.predict(ctx)
    print("\n%s  (max_hist=%d)" % (os.path.basename(p), pred.max_hist))
    print("  model_type=%s k=%d p_unknown=%.3f" % (pb.model_type, pb.k, pb.p_unknown))
    print("  mode0 prob=%.3f sigma_m=%.3f  final_xy=%s"
          % (pb.modes[0].prob, pb.modes[0].sigma_m,
             [round(float(x), 2) for x in pb.modes[0].xy[-1]]))
    print("  latency=%s ms" % pb.provenance.get("latency_ms"))
    probs = sorted((m.prob for m in pb.modes), reverse=True)
    print("  probs=%s" % [round(float(x), 3) for x in probs])
