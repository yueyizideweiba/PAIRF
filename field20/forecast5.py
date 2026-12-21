"""Controlled ablations: same splits, 8 modes, same selection metric and temperature fit."""
from road_fit import *
import road_fit as rf
from pathlib import Path
dst=out/'network5';dst.mkdir(exist_ok=True)
def model(name):
    n=MapQTP()
    if name=='wide':
        n.mix=nn.Sequential(nn.Linear(199,896),nn.SiLU(),nn.Linear(896,896),nn.SiLU(),nn.Linear(896,512),nn.SiLU())
        n.out=nn.Linear(512,89)
    return n
def value(net,d,name):
    if name!='shape':return loss(net,d)
    med,width,l,u=net(*d[:3]);err=med-d[-1][:,None];dist=err.norm(dim=-1)
    a=dist.mean(-1);fde=dist[:,:,-1]
    score=a+.18*fde
    b=score.argmin(1);i=torch.arange(len(a),device=dev)
    pin=(.05*width[i,b]+.5*(err[i,b].abs()-width[i,b]).relu()).mean()
    miss=(fde.min(1).values>2).float()
    p=(.7*F.one_hot(a.argmin(1),8)+.3*torch.softmax(-3*a.detach(),1))
    return score[i,b].mean()+.4*a[:,0].mean()+.2*pin+.12*F.cross_entropy(l,p)+.045*F.binary_cross_entropy_with_logits(u,miss)
def loadset(part):
    old=rf.root;rf.root=old.parent/'source5'
    d=data(part)
    rf.root=old
    return d
def fit(name,train,val,cal,seed=37):
    torch.manual_seed(seed); net=model(name).to(dev)
    if name=='quarter':
        ix=torch.cat([j*8000+torch.randperm(8000,generator=torch.Generator().manual_seed(380+j))[:2000] for j in range(22)])
        train=[t[ix] for t in train]
    if name=='base':
        net.load_state_dict(torch.load(out/'map37.pt',map_location=dev,weights_only=True));return net.eval()
    if (dst/(name+'.pt')).is_file():
        net.load_state_dict(torch.load(dst/(name+'.pt'),map_location=dev,weights_only=True));return net.eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,fused=True)
    best=np.inf;trace=[];epochs=48
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00004)
    for ep in range(epochs):
        for ids in torch.randperm(len(train[0]),device=dev).split(1024):
            opt.zero_grad(set_to_none=True);cost=value(net,[t[ids] for t in train],name)
            cost.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        sch.step()
        with torch.no_grad():
            a,b,i,_,l,*_=assess(net,val)
            ma,top=map(float,[a[i,b].mean(),a[i,l.argmax(1)].mean()]);score=ma+.5*top;trace.append([ep+1,ma,top])
            if score<best:
                best=score;pick=ep+1;state={k:v.clone() for k,v in net.state_dict().items()}
            if ep%8==0:print(name,*trace[-1],flush=True)
    net.load_state_dict(state);calibrate(net,cal)
    torch.save(net.cpu().state_dict(),dst/(name+'.pt'))
    (dst/(name+'.json')).write_text(json.dumps(dict(seed=seed,n=len(train[0]),best=pick,parameters=sum(p.numel() for p in net.parameters()),history=trace),indent=2))
    return net.to(dev).eval()
@torch.no_grad()
def evaluate(n,name):
    rows=[]
    for path in sorted((root.parent/'source5').glob('test*.npz')):
        ds=path.stem[5:]
        group='site' if (site/ds).exists() else 'main'
        z=np.load(path);_,q=np.unique(z['ids'],axis=0,return_index=True)
        d=[torch.as_tensor(z[k][q],device=dev)for k in ['x','m','v','gt']]
        xy,_,l,u=n(*d[:3]);dist=(xy-d[3][:,None]).norm(dim=-1)
        a=dist.mean(-1);f=dist[:,:,-1];idx=torch.arange(len(a),device=dev);k=l.argmax(1)
        z0=torch.stack([a[idx,k],a.amin(1),f[idx,k],f.amin(1),(f.amin(1)>2).float(),F.cross_entropy(l,a.argmin(1),reduction='none'),(u.sigmoid()-(f.amin(1)>2).float())**2],1)
        rows.append([name,group,ds,len(q),*z0.double().mean(0).cpu().numpy()])
    return rows
if __name__=='__main__':
    t,v,c=map(loadset,['train','val','cal'])
    res=[]
    for name in ['base','quarter','wide','shape']:
        n=fit(name,t,v,c)
        res+=evaluate(n,name)
        a=pd.DataFrame(res,columns='model split recording n topADE minADE topFDE minFDE miss nll brier'.split())
        a.to_csv(out/'forecasts5.csv',index=False)
        print(a.groupby(['model','split']).apply(lambda q:np.average(q.iloc[:,4:],axis=0,weights=q.n).round(5),include_groups=False).to_dict(),flush=True)
