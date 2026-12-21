"""Train with a recording-level validation split and separate score calibration."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import logsumexp
from prepare import load
from experiments.prediction.qtp_velocity import VelocityQTP
from experiments.prediction.model_cqr import MODEL_FORMAT_QTP

ROOT=Path('revision/results')
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(2)

def data(net,split):
    a=load(split)
    hist,vl,nei,gt,dom=[torch.as_tensor(v,device=DEVICE) for v in
                        [a['hist'],a['vl'],a['nei'],a['gt'],a['ids'][:,0]]]
    return (*net.features(hist,vl,nei),vl,dom,gt)

def step(net,x):
    qt,l,u=net.decode(x[:6],x[6],x[7])
    dist=(qt[...,1]-x[-1][:,None]).norm(dim=-1)
    ade=dist.mean(-1)
    best=ade.argmin(1)
    miss=(dist[:,:,-1].min(1).values>2).float()
    return qt,l,u,ade,best,miss

def loss(net,x):
    qt,l,u,ade,best,miss=step(net,x)
    i=torch.arange(len(l),device=DEVICE)
    e=x[-1][...,None]-qt[i,best]
    levels=l.new_tensor([.05,.5,.95])
    pin=torch.maximum(e*levels,e*(levels-1)).mean()
    target=(-ade.detach()/.22).softmax(1)
    rank=-(target*l.log_softmax(1)).sum(1).mean()
    return ade[i,best].mean()+.2*pin+.21*rank+.05*F.binary_cross_entropy_with_logits(u,miss)

@torch.no_grad()
def calibrate(net,cal):
    _,l,u,_,best,miss=step(net,cal)
    l,u,b,m=[v.cpu().numpy().astype(float) for v in [l,u,best,miss]]
    def obj(p):
        z=l*p[0]
        odds=p[1]*u+p[2]
        return np.mean(logsumexp(z,1)-z[np.arange(len(b)),b.astype(int)]+np.logaddexp(0,odds)-m*odds)
    fit=minimize(obj,[1.,1.,0.],bounds=[(.02,12),(.02,12),(-12,12)])
    if not fit.success: raise RuntimeError(fit.message)
    net.cal.copy_(net.cal.new_tensor(fit.x))

def train(seed,variant,epochs=65):
    torch.manual_seed(seed)
    net=VelocityQTP(variant).to(DEVICE)
    tr,val=data(net,range(6)),data(net,range(6,8))
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00004)
    best=float('inf')
    log=[]
    for ep in range(epochs):
        net.train()
        for idx in torch.randperm(len(tr[-1]),device=DEVICE).split(256):
            opt.zero_grad(set_to_none=True)
            cost=loss(net,[z[idx] for z in tr])
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            _,l,_,ade,b,_=step(net,val)
            i=torch.arange(len(b),device=DEVICE)
            ma,top=float(ade[i,b].mean()),float(ade[i,l.argmax(1)].mean())
            score=ma+.25*top
            log.append([ep+1,ma,top])
            if score<best:
                state={k:v.clone() for k,v in net.state_dict().items()}
                best,bep=score,ep+1
            if ep%10==4:print(variant,seed,ep+1,ma,top,flush=True)
    net.load_state_dict(state)
    calibrate(net,data(net,range(8,10)))
    signature=dict(decoder='velocity_v1',variant=variant,history=20,node_dim=14,
                   k_modes=8,future_len=15,dt=.2,quantiles=[.05,.5,.95])
    info=dict(seed=seed,variant=variant,best_epoch=bep,cal=net.cal.tolist(),validation=log,
              parameters=sum(p.numel() for p in net.parameters()))
    path=ROOT/f'{variant}_{seed}'
    torch.save(dict(format=MODEL_FORMAT_QTP,signature=signature,state_dict=net.cpu().state_dict(),
                    training=info),path.with_suffix('.pt'))
    path.with_suffix('.json').write_text(json.dumps(info,indent=2))

if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    for run in sys.argv[1:] or ['full:37','full:17','full:73','no_anchor:37','direct:37','no_neighbors:37']:
        v,s=run.split(':')
        train(int(s),v)
