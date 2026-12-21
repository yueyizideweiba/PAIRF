"""Paired diagnostics and controlled re-training of the QTP refinement stage."""
import json
from pathlib import Path
import numpy as np
import torch
import train_qtp_refinement as train
from train_qtp_refinement import MotionRefinement, stream, QuantileTrajectoryPredictor

OUT = Path("runs/qtp_study")
PARTS = "runs/cache/parts_h20"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def fit(data, val, seed, variant):
    torch.manual_seed(seed)
    head = MotionRefinement(128, 15).to(DEVICE)
    if variant == "no_attention":
        head.attention.register_forward_hook(lambda m, x, y: (torch.zeros_like(y[0]), None))
    if variant == "no_behavior":
        head.embedding.requires_grad_(False).zero_()
    if variant == "no_motion":
        head.scene.register_forward_pre_hook(lambda m, x: (
            torch.cat((x[0][:, :128], torch.zeros_like(x[0][:, 128:])), dim=1),))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 45, eta_min=0.00005)
    best = float("inf")
    history = []
    for epoch in range(1, 46):
        head.train()
        for idx in torch.randperm(len(data[-1]), device=DEVICE).split(256):
            context, motion, qt, logits, cv, scale, gt, _ = [v[idx] for v in data]
            out = head(context, motion, qt, logits, cv, scale)
            ade, pinball, rank, regret, behavior, unknown = train.loss_terms(out, cv, scale, gt)
            # Use the same FP32 addition order for every arm in the seed study.
            loss = ade + pinball + 0.1*unknown
            if variant != "no_ranking":
                loss = loss + 0.3*rank + 0.25*regret
            if variant != "no_behavior":
                loss = loss + 0.15*behavior
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.)
            optimizer.step()
        schedule.step()
        head.eval()
        metrics = train.evaluate(head, val)
        history.append([epoch, metrics["minADE"], metrics["top1_ADE"]])
        score = metrics["minADE"] + 0.25 * metrics["top1_ADE"]
        if score < best:
            best, best_epoch = score, epoch
            state = {k:v.detach().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(state)
    return head, best_epoch, history


@torch.no_grad()
def diagnostics(base, parts):
    ref = torch.load("runs/models/qtp_motion.pt", map_location=DEVICE, weights_only=False)
    model = QuantileTrajectoryPredictor.from_signature(ref["signature"]).to(DEVICE).eval()
    model.load_state_dict(ref["state_dict"])
    items = []
    for name, path in parts:
        samples = stream.load_part(path)
        for start in range(0,len(samples),48):
            batch = samples[start:start+48]
            nf,nm,ei,ef,em,ego,vl,dom,gt,sc = stream.TQ.collate(batch,DEVICE)
            predictions = []
            for net in (base,model):
                out = net(nf,nm,ei,ef,em,ego,ego_vel_local=vl,domain_id=dom,scale_m=sc)
                predictions += [(out["quantiles"][...,1]*sc[:,None,None,None]).cpu().numpy(),
                                out["logits"].softmax(-1).cpu().numpy()]
            t = torch.arange(1,16,device=DEVICE)*0.2
            cv = vl[:,None]*t[None,:,None]
            label = train.maneuver_label(gt[:,-1],cv[:,-1],sc)
            ids = [[s.meta[k] for k in ("domain","split_recording","recording_id","ego_id","frame","fps")] for s in batch]
            items.append([np.array(ids), (nf[:,:,0,:2]*sc[:,None,None]).cpu().numpy(),
                          nm[:,:,0].cpu().numpy(),(gt*sc[:,None,None]).cpu().numpy(),
                          (cv*sc[:,None,None]).cpu().numpy(),*predictions,
                          label.cpu().numpy(),out["motion_logits"].softmax(-1).cpu().numpy()])
    keys="ids hist valid gt cv base bp motion mp label behavior".split()
    np.savez_compressed(OUT/"trajectories.npz",**{k:np.concatenate(v) for k,v in zip(keys,zip(*items))})


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    ck = torch.load("runs/models/qtp_v2.pt",map_location=DEVICE,weights_only=False)
    base = QuantileTrajectoryPredictor.from_signature(ck["signature"]).to(DEVICE).eval()
    base.load_state_dict(ck["state_dict"])
    parts = {name:stream.discover(PARTS,name,20) for name in ("train","val","test")}
    diagnostics(base,parts["test"])
    print("diagnostic data saved",flush=True)
    data,val,test = [train.encode(base,parts[name],DEVICE) for name in parts]
    for seed in (37,73,109):
        for variant in ("full","no_motion","no_attention","no_behavior","no_ranking"):
            path = OUT/f"{variant}_{seed}.json"
            if path.exists():
                continue
            head,epoch,history = fit(data,val,seed,variant)
            report = dict(seed=seed,variant=variant,epoch=epoch,validation=history,
                          test=train.evaluate(head,test))
            path.write_text(json.dumps(report,indent=2),encoding="utf8")
            print(seed,variant,epoch,report["test"]["minADE"],report["test"]["top1_ADE"],flush=True)


if __name__ == "__main__":
    main()
