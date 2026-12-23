"""Ablate the information passed to equal-size encoders, keeping the decoder and objectives fixed."""
from pathlib import Path
from base import *
from prepare import root
out=Path(__file__).resolve().parent
class Interaction(MapQTP):
    def __init__(self,mode):
        super().__init__()
        assert mode in ('single','history','axis','current_axis')
        self.mode=mode
        self.edge=nn.Sequential(nn.Linear(35,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.query=nn.Linear(135,48)
        self.axis=nn.Sequential(nn.Linear(36,64),nn.SiLU(),nn.Linear(64,32),nn.Tanh())
        self.mix=nn.Sequential(nn.Linear(135+48+48+32,320),nn.SiLU(),nn.Linear(320,320),nn.SiLU(),nn.Linear(320,160),nn.SiLU())
    def forward(self,data,m,v):
        x,track,axes=data.split([151,140,36],1)
        track=track.reshape(-1,4,5,7)
        if self.mode in ('single','current_axis'):
            track=track[:,:,-1:].expand(-1,-1,5,-1)
        ok=track[:,:,-1,-1]
        e=self.edge(track.flatten(2))
        att=(self.query(x[:,:135])[:,None]*e).sum(-1)*(48**-.5)
        w=torch.softmax(att.masked_fill(ok==0,-1.e4),1)*ok
        ctx=(w[...,None]*e).sum(1)
        lane=self.axis(axes if self.mode in ('axis','current_axis') else axes*0)
        road=self.probes(m)
        y=self.out(self.mix(torch.cat([x[:,:135],road,ctx,lane],1)))
        a=x[:,122:124][:,None]+self.anchor[None]
        z=(y[:,:48].reshape(-1,8,2,3)@self.basis).transpose(2,3)+a[:,:,None]*self.basis[0,:,None]
        u=y[:,48:80].reshape(-1,8,2,2)
        d=.003+F.softplus(u[:,:,0:1]+u[:,:,1:2]*self.t[:,None]/3-1)*self.t[:,None]**1.5
        median=z+torch.stack([v[:,None]*self.t,torch.zeros_like(v[:,None]*self.t)],2)[:,None]
        return median,d,y[:,80:88]*self.cal[0],y[:,-1]*self.cal[1]+self.cal[2]
def data(part):
    files=sorted(root.glob(part+'_*.npz'))
    assert len(files)==(22 if part=='train' else 8)
    arrays=[dict(np.load(f)) for f in files]
    x,m,v,y,s,z=[torch.as_tensor(np.concatenate([a[k] for a in arrays]),device=dev) for k in ['x','m','v','gt','social','direction']]
    return [torch.cat([x,s.flatten(1),z],1),m,v,y]
def run(mode,seed=37,epochs=48):
    torch.manual_seed(seed)
    model=Interaction(mode).to(dev)
    train,val,cal=map(data,['train','val','cal'])
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00004)
    best=np.inf;trace=[]
    for ep in range(epochs):
        for ids in torch.randperm(len(train[0]),device=dev).split(1024):
            opt.zero_grad(set_to_none=True)
            cost=loss(model,[v[ids] for v in train])
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        sched.step()
        with torch.no_grad():
            a,b,i,_,l,*_=assess(model,val)
            ma,top,central=map(float,[a[i,b].mean(),a[i,l.argmax(1)].mean(),a[:,0].mean()])
            score=ma+.5*top
            trace.append([ep+1,ma,top,central])
            if score<best:
                state={k:v.clone() for k,v in model.state_dict().items()}
                best=score;pick=ep+1
            if ep%4==0:print(mode,*trace[-1],flush=True)
    model.load_state_dict(state)
    calibrate(model,cal)
    name=mode
    p=out/(name+str(seed))
    torch.save(model.cpu().state_dict(),p.with_suffix('.pt'))
    info=dict(seed=seed,epochs=epochs,n=len(train[0]),parameters=sum(p.numel() for p in model.parameters()),best_epoch=pick,cal=model.cal.tolist(),history=trace)
    p.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print('best',name,pick,trace[pick-1],model.cal.tolist(),flush=True)
if __name__=='__main__':
    import os
    out = Path(os.environ.get('PAIR_TRAIN_OUT', out))
    out.mkdir(parents=True, exist_ok=True)
    for seed in map(int,sys.argv[1:] or [37,41,53]):
        for mode in ('single','history','axis','current_axis'):
            if not (out/f'{mode}{seed}.json').exists():run(mode,seed)
