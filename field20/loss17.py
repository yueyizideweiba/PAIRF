"""Paired retraining. No calibration/test data for selection, no impact on the frozen planning weights."""
from road_fit import *
import time
dir17=out/'x17'/'loss'
dir17.mkdir(parents=True,exist_ok=True)
base=[.4,.2,.12,.045]
plans={'base':base}
for k,f in [('omit',0.),('twice',2.)]:
    for j,name in enumerate(['anchor','width','rank','miss']):
        a=base.copy();a[j]*=f;plans[k+'_'+name]=a
plans['equal']=[1.]*4
def run17(tag,seed,netdata):
    target=dir17/f'{tag}_{seed}.json'
    if target.exists():return
    train,val=netdata
    torch.manual_seed(seed)
    net=MapQTP(True).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,48,eta_min=.00004)
    best=float('inf');rows=[];clock=time.time()
    A,Q,C,M=plans[tag]
    for ep in range(48):
        for ids in torch.randperm(len(train[0]),device=dev).split(1024):
            opt.zero_grad(set_to_none=True)
            a,b,i,miss,l,u,err,width=assess(net,[v[ids] for v in train])
            pin=(.05*width+.5*(err-width).relu()).mean()
            rank=F.cross_entropy(l,b)
            cost=a[i,b].mean()+A*a[:,0].mean()+Q*pin+C*rank+M*F.binary_cross_entropy_with_logits(u,miss)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        sched.step()
        with torch.no_grad():
            a,b,i,m,l,u,e,w=assess(net,val)
            ma,top=map(float,[a[i,b].mean(),a[i,l.argmax(1)].mean()])
            row=dict(epoch=ep+1,minADE=ma,topADE=top,score=ma+.5*top,coverage=float((e<=w).float().mean()),Q=float((.05*w+.5*(e-w).relu()).mean()),CE=float(F.cross_entropy(l,b)),missBCE=float(F.binary_cross_entropy_with_logits(u,m)),missRate=float(m.mean()),brier=float(((u.sigmoid()-m)**2).mean()))
            rows.append(row)
            if row['score']<best:
                best=row['score'];pick=row;state={k:v.clone() for k,v in net.state_dict().items()}
    torch.save(state,target.with_suffix('.pt'))
    target.write_text(json.dumps(dict(seed=seed,variant=tag,weights=plans[tag],train=len(train[0]),val=len(val[0]),best=pick,history=rows),indent=2))
    print(tag,seed,round(time.time()-clock,2),pick,flush=True)
if __name__=='__main__':
    sets=[data(p) for p in ['train','val']]
    for seed in map(int,sys.argv[1:]):
        for tag in plans:run17(tag,seed,sets)
