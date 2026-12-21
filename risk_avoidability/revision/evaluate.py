"""Paired forecast audit. The model run used for risk is fixed to seed 37."""
from train import *
from prepare import DOM,aligned
from experiments.prediction import conformal as cf
from experiments.prediction.predictor_qtp import PredictorQTP
import pandas as pd
from scipy.special import softmax, expit

@torch.no_grad()
def infer(net,recs):
    x=data(net,recs)
    qt,l,u,ade,b,m=step(net,x)
    return [v.cpu().numpy() for v in [qt,l,u,x[-1],x[-2]]]

def score(q,y):
    # Anisotropic distance, both axes. No per-step mode switches for path coverage.
    sd=(q[...,2]-q[...,0])/(2*1.64485362695)
    return np.linalg.norm((q[...,1]-y[:,None])/sd.clip(min=1e-6),axis=-1)

def evaluate():
    test=load(range(12,16))
    a=aligned(test)
    ids=a['ids']
    y=a['gt']
    rows=[]; bins=[]; cover=[]; errors={}
    def add(name,xy,p,u=None):
        dist=np.linalg.norm(xy-y[:,None],axis=-1)
        ade=dist.mean(-1)
        win=ade.argmin(1)
        m=dist[:,:,-1].min(1)>2
        i=np.arange(len(y))
        top=ade[i,p.argmax(1)]
        err=dict(ADE=top,FDE=dist[i,p.argmax(1),-1],minADE=ade.min(1),
                 minFDE=dist[:,:,-1].min(1),MR2=m,
                 FDE_at_minADE=dist[i,win,-1],NLL=-np.log(p[i,win].clip(min=1e-12)),
                 multiclass_Brier=((p-np.eye(p.shape[1])[win])**2).sum(1))
        if u is not None:
            err.update(Brier=(u-m)**2,p_miss=u)
        errors[name]=err
        for d,ds in enumerate(DOM+('All',)):
            k=ids[:,0]==d if d<4 else np.ones(len(y),bool)
            row=dict(model=name,domain=ds,n=k.sum(),**{k1:v[k].mean() for k1,v in err.items()})
            if u is not None:
                ece=0
                for j in range(10):
                    z=k&(np.minimum((u*10).astype(int),9)==j)
                    if not z.any():continue
                    ece+=z.sum()*abs(u[z].mean()-m[z].mean())/k.sum()
                    bins.append(dict(model=name,domain=ds,bin=j,n=z.sum(),p=u[z].mean(),freq=m[z].mean()))
                row['ECE']=ece
            rows.append(row)
    for k in ('GRU','Transformer'):add(k,a[k],a[k+'_p'])
    add('QTP-motion',a['QTP'][...,1],a['weights'][:,:8]/a['weights'][:,:8].sum(1,keepdims=True),a['weights'][:,8])
    for path in sorted(ROOT.glob('*.pt')):
        net=PredictorQTP(str(path)).model.to(DEVICE)
        qt,l,u,gt,dom=infer(net,range(12,16))
        add(path.stem,qt[...,1],softmax(l,1),expit(u))
        if path.stem!='full_37': continue
        qc,_,_,yc,dc=infer(net,range(10,12))
        cs=score(qc,yc)
        ts=score(qt,y)
        cal=cf.fit(cs.min(1).tolist(),.05,[DOM[v] for v in dc])
        cal.update(score='min_k local diagonal Mahalanobis',path_q={},checkpoint=path.name)
        for d,ds in enumerate(DOM):
            q=cal['groups'][ds]['q']
            z=ts[dom==d]
            hit=z.min(1)<=q
            path_q=cf._conformal_quantile(cs[dc==d].max(2).min(1),.05)
            cal['path_q'][ds]=path_q
            cover.append(dict(domain=ds,ncal=(dc==d).sum(),n=len(z),marginal=hit.mean(),
                         switched=hit.all(1).mean(),same_mode=(z<=q).all(2).any(1).mean(),
                         simultaneous=(z.max(2).min(1)<=path_q).mean(),path_q=path_q,
                         width_ratio=path_q/np.mean(q)))
        (ROOT/'region.json').write_text(json.dumps(cal,indent=2))
        np.savez_compressed(ROOT/'test.npz',ids=ids,qt=qt,gt=y,p=softmax(l,1),u=expit(u),cv=a['CV'],gru=a['GRU'][np.arange(len(y)),a['GRU_p'].argmax(1)])
        t,b,c=net.cal.tolist()
        add('uncalibrated',qt[...,1],softmax(l/t,1),expit((u-c)/b))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'prediction.csv',index=False)
    pd.DataFrame(bins).to_csv(ROOT/'bins.csv',index=False)
    pd.DataFrame(cover).to_csv(ROOT/'coverage.csv',index=False)
    print(df[df.domain=='All'].round(5).to_string(index=False))
    print(pd.DataFrame(cover))
    boot=[]
    for ref in ['GRU','Transformer','QTP-motion','uncalibrated']:
        for key in ['ADE','minADE','minFDE','MR2','NLL','Brier']:
            if key not in errors[ref]:continue
            diff=errors['full_37'][key]*1.-errors[ref][key]
            groups=[diff[(ids[:,0]==d)&(ids[:,1]==r)] for d in range(4) for r in range(12,16)]
            rng=np.random.default_rng(37)
            idx=rng.integers(0,4,(5000,4,4))+4*np.arange(4)[None,:,None]
            vals=np.array([g.sum() for g in groups])[idx].sum((1,2))/np.array([len(g) for g in groups])[idx].sum((1,2))
            lo,hi=np.quantile(vals,[.025,.975])
            boot.append(dict(ref=ref,key=key,diff=diff.mean(),lo=lo,hi=hi))
    pd.DataFrame(boot).to_csv(ROOT/'paired.csv',index=False)

if __name__=='__main__':evaluate()
