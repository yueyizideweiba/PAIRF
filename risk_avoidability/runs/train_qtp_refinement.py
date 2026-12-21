"""Train a motion-conditioned second stage on frozen QTP forecasts."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

import train_qtp_stream as stream
from experiments.prediction.model_cqr import QuantileTrajectoryPredictor
from experiments.prediction.qtp_refinement import MotionRefinement, maneuver_label


@torch.no_grad()
def encode(base, parts, device):
    columns = None
    for _, path in parts:
        samples = stream.load_part(path)
        for start in range(0, len(samples), 48):
            batch = samples[start:start + 48]
            nf, nm, ei, ef, em, ego, vl, dom, gt, sc = stream.TQ.collate(batch, device)
            out = base(nf, nm, ei, ef, em, ego, ego_vel_local=vl, domain_id=dom, scale_m=sc)
            motion = MotionRefinement.history_features(nf, nm, int(ego[0]), vl, sc)
            t = torch.arange(1, base.future_len+1, device=device) * base.dt
            cv = vl[:, None] * t[None, :, None]
            fields = [out["context"], motion, out["quantiles"], out["logits"], cv, sc, gt, dom]
            if columns is None:
                columns = [[] for _ in fields]
            for chunks, value in zip(columns, fields):
                chunks.append(value)
        del samples
    if not columns:
        raise ValueError("Empty recording split")
    return [torch.cat(chunks) for chunks in columns]


def loss_terms(out, cv, scale, gt):
    qt, logits = out["quantiles"], out["logits"]
    errors = (gt[:, None, :, :, None] - qt) * scale[:, None, None, None, None]
    dist = errors[..., 1].norm(dim=-1)
    ade = dist.mean(-1)
    best = ade.detach().argmin(-1)
    winner = errors[torch.arange(len(gt), device=gt.device), best]
    levels = gt.new_tensor([0.05, 0.5, 0.95])
    pinball = torch.maximum(winner*levels, winner*(levels-1)).mean()
    scores = logits[:, :-1]
    target = (-ade.detach()/0.35).softmax(-1)
    rank = -(target * scores.log_softmax(-1)).sum(-1).mean()
    regret = (scores.softmax(-1)*(ade-ade.min(-1, keepdim=True).values).detach().clamp_max(8)).sum(-1).mean()
    miss = (dist[:, :, -1].detach().min(-1).values > 2).float()
    unknown = F.binary_cross_entropy_with_logits(logits[:, -1]-scores.logsumexp(-1), miss)
    behavior = F.cross_entropy(out["motion_logits"], maneuver_label(gt[:, -1], cv[:, -1], scale))
    return ade.min(-1).values.mean(), pinball, rank, regret, behavior, unknown


def objective(out, cv, scale, gt):
    ade, pinball, rank, regret, behavior, unknown = loss_terms(out, cv, scale, gt)
    return ade + pinball + 0.3*rank + 0.25*regret + 0.15*behavior + 0.1*unknown


@torch.no_grad()
def evaluate(head, data):
    rows = []
    for idx in torch.arange(len(data[-1]), device=data[-1].device).split(256):
        context, motion, qt, logits, cv, scale, gt, dom = [v[idx] for v in data]
        if head is not None:
            out = head(context, motion, qt, logits, cv, scale)
            qt, logits = out["quantiles"], out["logits"]
        dist = (qt[..., 1]-gt[:, None]).norm(dim=-1)*scale[:, None, None]
        ade = dist.mean(-1)
        best = ade.argmin(-1)
        sample = torch.arange(len(gt), device=gt.device)
        top = logits[:, :-1].argmax(-1)
        fde = dist[sample, best, -1]
        rows.append(torch.stack((dom, ade[sample, best], fde, ade[sample, top],
                                 (fde > 2).float()), dim=1))
    values = torch.cat(rows).cpu()
    def summary(subset):
        return dict(n=len(subset), **dict(zip(("minADE", "FDE_at_minADE", "top1_ADE", "miss_at_2m"),
                                              subset[:, 1:].mean(0).tolist())))
    report = summary(values)
    report["per_dataset"] = {name: summary(values[values[:, 0] == i])
                             for i, name in enumerate(("inD", "rounD", "highD", "exiD"))}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", default="runs/models/qtp_v2.pt")
    parser.add_argument("--parts", default="runs/cache/parts_h20")
    parser.add_argument("--out", default="runs/models/qtp_motion.pt")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    sig = ck["signature"]
    if sig.get("refinement_width") or tuple(sig["quantiles"]) != (0.05, 0.5, 0.95):
        raise ValueError("Expected a base QTP checkpoint with 5/50/95 percentiles")
    base = QuantileTrajectoryPredictor.from_signature(sig).to(device).eval()
    base.load_state_dict(ck["state_dict"])
    def split(name):
        data = encode(base, stream.discover(args.parts, name, sig["history"]), device)
        print(name, len(data[-1]), flush=True)
        return data
    train, val = split("train"), split("val")
    head = MotionRefinement(sig["d"], sig["future_len"]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.00005)
    best = float("inf")
    for ep in range(1, args.epochs+1):
        head.train()
        for idx in torch.randperm(len(train[-1]), device=device).split(256):
            context, motion, qt, logits, cv, sc, gt, _ = [v[idx] for v in train]
            out = head(context, motion, qt, logits, cv, sc)
            loss = objective(out, cv, sc, gt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
        sched.step()
        head.eval()
        result = evaluate(head, val)
        score = result["minADE"] + 0.25 * result["top1_ADE"]
        if score < best:
            best, best_ep = score, ep
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        if ep % 5 == 0 or ep == 1:
            print(ep, result["minADE"], result["top1_ADE"], flush=True)
    head.load_state_dict(best_state)
    test = split("test")
    results = {key: {"base": evaluate(None, data), "refined": evaluate(head, data)}
               for key, data in (("val", val), ("test", test))}
    base.refinement = head
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    training = dict(base=args.init, epochs=args.epochs, best_epoch=best_ep,
                    seed=args.seed, n_train=len(train[-1]), selection="val minADE + 0.25 top1_ADE")
    torch.save(dict(format=ck["format"], signature={**sig, "refinement_width": 192},
                    split=ck["split"], state_dict=base.cpu().state_dict(), training=training,
                    eval=results), path)
    path.with_suffix(".json").write_text(json.dumps(dict(training=training, **results), indent=2),
                                         encoding="utf8")
    print(path, results["test"]["refined"], flush=True)


if __name__ == "__main__":
    main()
