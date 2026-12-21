"""Same recording split and history for motion and neural baselines."""
from journal_infer import *
from train_qtp_stream import discover,load_part
from torch import nn
import torch.nn.functional as F
from experiments.prediction.predictor_qtp import DOMAINS


def load(split):
    xs=[];ys=[];groups=[];aid=[]
    for _,path in discover("runs/cache/parts_h20",split,20):
        for s in load_part(path):
            g=s.graph
            norm=g.normalizer
            a=g.node_feat[:,0]
            c,v=np.cos(norm.yaw),np.sin(norm.yaw)
            vel=(a[:,2:4]*norm.scale_m)@np.array([[c,-v],[v,c]])
            valid=g.node_mask[:,0,None]
            assert len(a)<=20
            xs.append(np.pad(np.c_[a[:,:2]*norm.scale_m,vel,(vel-vel[-1])*valid,a[:,6:8],valid],((20-len(a),0),(0,0))))
            ys.append(norm.to_local(s.gt_xy)*norm.scale_m)
            groups.append(s.meta["domain"])
            aid.append([s.meta[k] for k in ("domain","split_recording","recording_id","ego_id","frame","fps")])
    return [torch.tensor(np.array(v),device=device,dtype=dtype) for v,dtype in zip(
              (xs,ys,groups,aid),(torch.float32,torch.float32,torch.long,torch.long))]


class Network(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.emb=nn.Linear(9,96)
        self.ds=nn.Embedding(4,96)
        if kind=="GRU":
            self.net=nn.GRU(96,96,2,batch_first=True,dropout=.1)
        else:
            self.pos=nn.Parameter(torch.randn(1,20,96)*.025)
            self.net=nn.TransformerEncoder(nn.TransformerEncoderLayer(
                     96,4,256,.1,batch_first=True,activation="gelu"),2,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,256),nn.SiLU(),nn.Linear(256,248))

    def forward(self,x,dom):
        h=self.emb(torch.cat([x[:,:,:4]/12,x[:,:,4:]],-1))
        h=self.net(h)[0] if self.kind=="GRU" else self.net(h+self.pos,src_key_padding_mask=x[:,:,8]<.5)
        out=self.head(h[:,-1]+self.ds(dom)*.1)
        traj=constant(x)[:,None]+out[:,:240].reshape(-1,8,15,2)*times[None,None,:,None]**1.5
        return traj,out[:,240:]


times=torch.arange(1,16,device=device)*.2
def constant(x):
    return x[:,-1,None,2:4]*times[None,:,None]


@torch.no_grad()
def infer(model,data):
    tx,ty,td,_=data
    p=[];s=[]
    model.eval()
    for x,d in zip(tx.split(256),td.split(256)):
        tr,logits=model(x,d)
        p.append(tr)
        s.append(logits)
    paths=torch.cat(p)
    scores=torch.cat(s)
    best=paths[torch.arange(len(td),device=device),scores.argmax(1)]
    dist=(paths-ty[:,None]).norm(dim=-1)
    ade=dist.mean(-1).min(1).values.mean()
    top=(best-ty).norm(dim=-1).mean()
    return float(ade+.25*top),paths.cpu().numpy(),scores.softmax(-1).cpu().numpy()


def train(kind,tr,val):
    torch.manual_seed(37)
    model=Network(kind).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,65,eta_min=.00004)
    best=1e9
    for ep in range(65):
        model.train()
        for idx in torch.randperm(len(tr[0]),device=device).split(256):
            x,y,d=[t[idx] for t in tr[:3]]
            p,logits=model(x,d)
            ade=(p-y[:,None]).norm(dim=-1).mean(-1)
            loss=ade.min(1).values.mean()-.3*((-ade.detach()/.35).softmax(-1)*logits.log_softmax(-1)).sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
        sched.step()
        score,_,_=infer(model,val)
        if score<best:
            best=score
            torch.save(dict(state=model.state_dict(),epoch=ep+1,score=score,kind=kind),ROOT/(kind+".pt"))
        if ep%10==0: print(kind,ep,score,flush=True)
    model.load_state_dict(torch.load(ROOT/(kind+".pt"),map_location=device,weights_only=False)["state"])
    return model


if __name__=="__main__":
    tr,val,test=[load(s) for s in ("train","val","test")]
    x,y,d,ids=test
    c=constant(x)
    acc=(x[:,-1,2:4]-x[:,-6,2:4])/.2*x[:,-6,8,None]
    ca=c+.5*acc[:,None]*times[None,:,None]**2
    results=dict(ids=ids.cpu().numpy(),CV=c.cpu().numpy(),CA=ca.cpu().numpy(),gt=y.cpu().numpy())
    results["yaw"]=np.array([s.graph.normalizer.yaw for _,path in discover("runs/cache/parts_h20","test",20) for s in load_part(path)])
    qtp=PredictorQTP(CK)
    qtp.model.to(device)
    from train_qtp_refinement import encode
    for split in ("test",):
        features=encode(qtp.model,discover("runs/cache/parts_h20",split,20),device)
        results["QTP"]=(features[2]*features[5][:,None,None,None,None]).cpu().numpy()
        results["weights"]=features[3].softmax(-1).cpu().numpy()
        assert np.max(np.abs(results["QTP"][...,1]-np.load("runs/qtp_study/trajectories.npz")["motion"]))<1e-4
    for name in ("GRU","Transformer"):
        model=train(name,tr,val)
        _,results[name],results[name+"_p"]=infer(model,test)
        np.savez_compressed(ROOT/"forecasts.npz",**results)
        print(name,results[name].shape,flush=True)
