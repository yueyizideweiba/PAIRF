"""Paired warning-score comparison using the archived future-trajectory conflict labels."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "runs/replay_comparison"
lab = json.loads((ROOT / "runs/kg_cases/labels_compound.json").read_text("utf8"))
rows = []
for ds in ("inD", "exiD", "highD", "rounD"):
    doc = json.loads((ROOT / "runs/paper" / (ds + ".json")).read_text("utf8"))
    for case in doc["cases"]:
        rid = case["recording"]
        ego = case["ego"]
        for point in case["series"]:
            target = lab[ds][f"r{rid}_{ego}"].get(str(point["frame"]))
            if target is None:
                continue
            rows.append(
                dict(
                    dataset=ds,
                    recording=rid,
                    ego=ego,
                    frame=point["frame"],
                    y=target["haz"],
                    p0=point["p_hit0"],
                    ttc=1 / (0.01 + max(0, point["ttc"]))
                    if point["ttc"] is not None
                    else 0,
                    thw=1 / (0.01 + max(0, point["thw"]))
                    if point["thw"] is not None
                    else 0,
                )
            )
d = pd.DataFrame(rows)
d.to_csv(out / "warning_frames.csv", index=False)
groups = [g.index.to_numpy() for _, g in d.groupby(["dataset", "recording"])]
rng = np.random.default_rng(307233)
intervals = {m: [] for m in ["ttc", "thw"]}
y = d.y.to_numpy()
scores = {m: d[m].to_numpy() for m in ["p0", "ttc", "thw"]}
for _ in range(1000):
    ids = np.concatenate(
        [groups[i] for i in rng.integers(len(groups), size=len(groups))]
    )
    if len(np.unique(y[ids])) < 2:
        continue
    auc = roc_auc_score(y[ids], scores["p0"][ids])
    for m in intervals:
        intervals[m].append(auc - roc_auc_score(y[ids], scores[m][ids]))
res = {
    "n": len(d),
    "positive": int(sum(y)),
    "recordings": len(groups),
    "auc": {m: roc_auc_score(y, s) for m, s in scores.items()},
    "ap": {m: average_precision_score(y, s) for m, s in scores.items()},
    "delta_auc_ci": {
        m: list(np.quantile(v, [0.025, 0.975])) for m, v in intervals.items()
    },
}
(out / "warning_scores.json").write_text(json.dumps(res, indent=2), "utf8")
print(res)
