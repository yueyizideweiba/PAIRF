"""Frozen model, locations excluded from training/calibration and previous manuscript experiments."""
from paired_study import J, ROOT, ts, sat_margin, inputs, quadrature, expand, choose, here, tmp
from experiments.solver.comparison import scores
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import chain
import tempfile,pickle

sites={'inD':{3:[30,31,32]}, 'exiD':{2:[39,40],3:[53,54],4:[61,62],5:[73,74],6:[78,79]},
       'highD':{6:[58,59,60]}}
work=Path(tempfile.gettempdir())/'pair_field_locations'
work.mkdir(exist_ok=True)
out=here/'study'

def select(cur,tr,f):
    """Pick one approaching encounter by observable geometry before checking completeness."""
    eligible=[i for i in sorted(cur) if f-19 in tr[i]]
    if len(eligible)<2:return
    states=[cur[i] for i in eligible]
    v=np.array([s.velocity for s in states])
    z=np.array([s.position for s in states])
    dp=z[None]-z[:,None]
    dv=v[None]-v[:,None]
    d=np.linalg.norm(dp,axis=-1)
    t=np.clip(-(dp*dv).sum(-1)/np.maximum((dv**2).sum(-1),1e-6),0,3)
    cost=np.linalg.norm(dp+t[...,None]*dv,axis=-1)+.1*d
    moving=np.array([s.cls=='car' and np.linalg.norm(s.velocity)>2 and s.dimensions[2]<7 for s in states])
    cost[(d>60)|(d<2)|~moving[:,None]]=np.inf
    if not np.isfinite(cost).any():return
    e=eligible[np.argmin(cost.min(1))]
    distances=sorted((np.linalg.norm(np.subtract(w.position,cur[e].position)),i) for i,w in cur.items() if i!=e)
    return e,[i for r,i in distances[:5] if r<=60]

def run(ds,loc,rid,net,cal):
    root=J.REG.resolve_data_dir(ds,J.C.load_config())
    meta=pd.read_csv(J.REG._pick(root,rid,'recordingMeta.csv')).iloc[0]
    assert meta.locationId==loc and meta.frameRate==25
    fs=np.arange(25,int(float(meta.duration)*25)-75,125)
    tr,cur=J.read(ds,rid,{int(f+j) for f in fs for j in (0,20,40,60,75)})
    windows=[]
    candidates=0
    for f in map(int,fs):
        a=select(cur[f],tr,f)
        if not a:continue
        e,ids=a
        candidates+=1
        if any(f-19 not in tr[i] or any(f+j not in tr[i] for j in range(1,76)) for i in ids):continue
        windows.append((f,e,ids))
    req=sorted({(f,i) for f,e,ids in windows for i in ids})
    pred=J.predict(net,ds,tr,cur,req,cal)
    rows=[]
    for f,e,ids in windows:
        pp=[]
        for i in ids:
            gt=np.array([(*tr[i][j].position,tr[i][j].yaw) for j in range(f+1,f+76)])
            pp.append((cur[f][e],cur[f][i],pred[f,i],gt,None))
        rows.append((e,dict(frame=f,ids=ids),pp))
    (work/f'{ds}_{rid}').write_bytes(pickle.dumps((ds,rid,rows),protocol=5))
    parts=[x for _,_,pp in rows for x in pp]
    result=[]
    for j in range(0,len(parts),144):
        es,os,pr,gt,_=zip(*parts[j:j+144])
        s,_=inputs(es,os,pr)
        q=expand(quadrature(s,[[0,0]])[...,0]).clip(0,1)
        ru=scores(es,os,pr,'ru',hold=True)[:,0,0]
        gl=scores(es,os,pr,'conditional',hold=True)[:,0,0]
        sat=sat_margin(es,os,gt,ts)<=0
        result.extend(zip(q,sat,ru,gl))
    it=iter(result)
    output=[]
    for e,r,pp in rows:
        q,sat,ru,gl=map(lambda x:np.stack(x,-1),zip(*(next(it) for i in pp)))
        v=choose(q)
        row=dict(ds=ds,loc=loc,r=rid,e=e,f=r['frame'],pairs=len(pp),label=int(sat[:,0].any()),
                 path=v['risk'][0,0],ru=ru.max(),conditional=1-(1-gl).prod())
        for key in ['selected','unguarded']:
            k=v[key]
            row[key]=k
            row[key+'_hit']=int(sat[:,k].any())
            row[key+'_new']=int((sat[:,k]>sat[:,0]).any())
        output.append(row)
    print(ds,loc,rid,len(fs),candidates,len(output),sum(y['label'] for y in output),flush=True)
    return output, [ds,loc,rid,len(fs),candidates,len(output)]

def main():
    net=J.PredictorQTP(str(ROOT/'full_37.pt'))
    net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    a,b=[],[]
    for ds,locations in sites.items():
        for loc,ids in locations.items():
            for rid in ids:
                x,t=run(ds,loc,rid,net,cal)
                a.extend(x);b.append(t)
    pd.DataFrame(a).to_csv(out/'heldout.csv',index=False)
    pd.DataFrame(b,columns='ds loc r sampled eligible complete'.split()).to_csv(out/'locations.csv',index=False)

if __name__=='__main__':main()
