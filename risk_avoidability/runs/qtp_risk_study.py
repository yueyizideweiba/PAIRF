"""Matched, recording-held-out risk evaluation using the existing proxy labels."""
import csv
import dataclasses
import json
import math
from pathlib import Path
import sys

import train_qtp_v2  # project paths and LevelX data roots
import torch
from tools.benchmark_risk_methods import ACS, CF, REG, LA, PARAMS, C, RB
from experiments.prediction.predictor_qtp import PredictorQTP

OUT = Path("runs/qtp_study")
torch.set_num_threads(1)


def keep_risk(ctx, batches):
    # Only u0 is needed for the ROC. Verify equality against the complete solver per case.
    state = ctx.tracks[ctx.ego_id][ctx.frame]
    u0 = ACS.build_actionset(state, [], PARAMS, 3., .2).u0
    velocity = (state.velocity[0], 0., state.velocity[1])
    result = ACS.rollout(ACS._pose_of(state), velocity, u0, 3., .2, PARAMS, dims=state.dimensions)
    result.update(dt=.2, horizon_s=3.)
    known, unknown = {}, []
    for pid,batch in batches.items():
        other = ctx.tracks[pid][ctx.frame]
        modes, pu = ACS.from_batch(batch,pid,other.cls,other.dimensions,.2,15,yaw0=other.yaw)
        known[pid] = ACS._participant_risk_analytic(result,modes,state.dimensions)["known_hit"]
        reach = ACS.unknown_contact_probability(result["poses"],state.dimensions,other.position,
                     other.velocity,other.dimensions,.2,a_max=4.,agent_yaw=other.yaw)["p"]
        unknown.append(pu*reach)
    return min(1.,ACS._scene_p_hit(known)+max(unknown))


def main():
    cfg = C.load_config()
    pairs = [(PredictorQTP("runs/models/qtp_v2.pt"),CF.load(str(OUT/"conformal_v2_95.json"))),
             (PredictorQTP("runs/models/qtp_motion.pt"),CF.load("runs/models/conformal_qtp_motion_95.json"))]
    assert all(cal for _,cal in pairs)
    for path in sorted(Path("runs/benchmark/labels_pred").glob("*.json")):
        ds, number = path.stem.split("_")
        rid = int(number)
        if rid < 12 + int(ds=="highD") or (len(sys.argv)>1 and ds not in sys.argv[1:]):
            continue
        target = OUT/("risk_"+path.stem+".csv")
        if target.exists():
            continue
        data = json.loads(path.read_text(encoding="utf8"))[ds]
        root = REG.resolve_data_dir(ds,cfg)
        rec = LA.read_recording(ds,root,rid)
        rows = []
        for key,labels in data.items():
            ego = int(key.split("_")[1])
            checked = False
            for f in sorted(map(int,labels))[::20]:
                win = LA.build_window(ds,rid,f,ego,history_frames=20,future_frames=round(3*rec["fps"]),
                                      data_dir=root,config=cfg,require_future=False)
                ctx = win.online_context()
                state = ctx.tracks[ego][f]
                near = sorted((math.dist(state.position,tr[f].position),i)
                              for i,tr in ctx.tracks.items() if i!=ego and f in tr)
                ids = [i for d,i in near[:5] if d<=60]
                if not ids:
                    continue
                others = [ctx.tracks[i][f] for i in ids]
                baselines = RB.all_baselines(state,others,hist=[v for _,v in sorted(ctx.tracks[ego].items())],
                                             fps=rec["fps"])
                row = [ds,rid,ego,f,len(ids),labels[str(f)]["haz"],baselines["s_ttc"]]
                for predictor,cal in pairs:
                    batches = {}
                    for i in ids:
                        b = predictor.predict(dataclasses.replace(ctx,ego_id=i))
                        batches[i] = CF.apply_to_batch(b,cal,group=ds)[0]
                    score = keep_risk(ctx,batches)
                    row.append(score)
                    if not checked:
                        full = ACS.solve(ctx,batches,PARAMS,horizon_s=3.,dt=.2,epsilon=.05,
                                         estimator="analytic",unknown_policy="reachability")
                        assert abs(full.p_hit0-score)<1e-7, (score,full.p_hit0)
                        row.extend([full.a_c,full.a_e,full.phase])
                    else:
                        row.extend([""]*3)
                checked = True
                rows.append(row)
        with target.open("w",newline="") as file:
            writer = csv.writer(file)
            writer.writerow("dataset recording ego frame participants haz ttc base base_ac base_ae base_phase motion motion_ac motion_ae motion_phase".split())
            writer.writerows(rows)
        LA._REC_CACHE.clear()
        del rec
        print(path.stem,len(rows),flush=True)


if __name__ == "__main__":
    main()
