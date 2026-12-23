"""Loss sensitivity on validation recordings only. No calibration or test-set optimization."""
from train import *
import pandas as pd

def run_one(variant, seed, train, val):
    torch.manual_seed(seed)
    model=Interaction('axis').to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,48,eta_min=.00004)
    scales=np.array([.4,.2,.12,.045])
    if variant<4:scales[variant]=0
    if variant==4:scales[:]=1
    if 6<=variant<=9:scales[variant-6]*=2
    if variant==5:
        model.load_state_dict(torch.load(out/f'axis{seed}.pt',map_location=dev,weights_only=True))
        model.cal.copy_(model.cal.new_tensor([1.,1.,0.]))
    best=np.inf;rows=[]
    for ep in range(48 if variant!=5 else 1):
        if variant!=5:
            for ids in torch.randperm(len(train[0]),device=dev).split(1024):
                opt.zero_grad(set_to_none=True)
                a,b,i,miss,l,u,err,width=assess(model,[v[ids] for v in train])
                pin=(.05*width+.5*(err-width).relu()).mean()
                cost=a[i,b].mean()+scales[0]*a[:,0].mean()+scales[1]*pin+scales[2]*F.cross_entropy(l,b)+scales[3]*F.binary_cross_entropy_with_logits(u,miss)
                cost.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
            sched.step()
        with torch.inference_mode():
            a,b,i,miss,l,u,err,width=assess(model,val)
            pin=(.05*width+.5*(err-width).relu()).mean()
            ma,top=map(float,[a[i,b].mean(),a[i,l.argmax(1)].mean()])
            epoch=ep+1 if variant!=5 else json.loads((out/f'axis{seed}.json').read_text())['best_epoch']
            rows.append(dict(seed=seed,mode=['noaux','nowidth','norank','nomiss','equal','default','aux2','width2','rank2','miss2'][variant],epoch=epoch,
                    minADE=ma,topADE=top,objective=ma+.5*top,pin=float(pin),coverage=float((err<=width).float().mean()),missCE=float(F.binary_cross_entropy_with_logits(u,miss))))
    return rows
if __name__=='__main__':
    train,val=map(data,['train','val'])
    rows=[]
    for k in [5,0,1,2,3,4,6,7,8,9]:
        for seed in [37,41,53]:
            rows+=run_one(k,seed,train,val)
            t=pd.DataFrame(rows)
            t.to_csv(out/'loss_history.csv',index=False)
            sel=t.loc[t.groupby(['mode','seed']).objective.idxmin()]
            sel.to_csv(out/'loss_best.csv',index=False)
            print(sel.groupby('mode')[['minADE','topADE','pin','coverage','missCE']].mean().round(6),flush=True)
