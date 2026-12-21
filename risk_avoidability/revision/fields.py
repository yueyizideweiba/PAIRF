"""Recompute conditional fields in the ego frame. Verify center against online API and replay."""
from replay import *
from experiments.solver.paired_braking import solve_block_approximation
import pandas as pd

def field(ds,rid,e,f,aid,net,ref,cal):
    tr,cur=J.read(ds,rid,[f])
    ctx=J.context(ds,rid,e,f,tr,cur)
    record=json.loads((OUT/f'{ds}_{rid}.json').read_text())
    row=next(z for c in record['cases'] if c['ego']==e for z in c['rows'] if z['frame']==f)
    ids=row['ids']
    pred=J.predict(net,ds,tr,cur,[(f,i) for i in ids],cal)
    batches={}
    for i in ids:
        b=ref.predict(J.context(ds,rid,i,f,tr,cur))
        J.CF.apply_to_batch(b,cal,group=ds)
        batches[i]=b
    result=solve_block_approximation(ctx,batches)
    error=np.max(abs(result['pair']-np.array(row['pair'])[...,np.argsort(ids)]))
    assert error<1e-3,(error,ds)
    ego=cur[f][e]
    w,_,l=ego.dimensions
    exz,eyaw=geometry([ego])
    yaw=eyaw[0]
    rot=np.array([[np.sin(yaw),np.cos(yaw)],[-np.cos(yaw),np.sin(yaw)]])
    hx=18 if ds in ('highD','exiD') else 12
    xx,yy=np.meshgrid(np.linspace(-hx,hx,121),np.linspace(-hx*.65,hx*.65,79))
    grid=np.stack([xx,yy],-1).reshape(-1,2)@rot
    scores=[]
    for a in [0,aid]:
        surv=np.ones((2,len(grid)))
        for i in ids:
            xy,cov,p=pred[f,i]
            o=cur[f][i]
            ow,_,ol=o.dimensions
            paths=np.concatenate([xy,(o.position+np.array(o.velocity)*T[:,None])[None]])
            cv=np.concatenate([cov,(T[:,None]**4*np.array([1,0,1]))[None]])
            for d in range(2):
                if d and a==0:
                    surv[1]=surv[0]
                    continue
                h=np.concatenate([J.contact(paths,cv,o.yaw,ow,ol,exz[0,d,a]+g[:,None,None],yaw,w,l)
                                  for g in np.array_split(grid,24)])
                surv[d]*=1-h@p
        scores.append((1-surv.min(0)).reshape(xx.shape))
    vals=np.array(scores)[:,39,60]
    assert np.max(abs(vals-result['risk'].max(0)[[0,aid]]))<1e-3
    np.savez(ROOT/f'map_{ds}.npz',xx=xx,yy=yy,scores=scores,ids=ids,frame=f,ego=e,rid=rid,
             a=aid,vals=vals,online_error=error,dimensions=[l,w])
    print(ds,rid,e,f,aid,vals,error,flush=True)

if __name__=='__main__':
    df=pd.read_csv(ROOT/'windows.csv')
    net,ref=[J.PredictorQTP(str(ROOT/'full_37.pt')) for _ in range(2)]
    net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    for ds,x in df[(df.a>0)&df.complete].groupby('ds'):
        r=x.sort_values('gain').iloc[int(.85*len(x))]
        field(ds,r.r,r.e,r.f,r.a,net,ref,cal)
