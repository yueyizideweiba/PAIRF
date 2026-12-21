"""Recompute all journal windows, using identical traffic for each action and both latencies."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'runs'))
import journal_infer as J
from experiments.solver.paired_braking import ACTIONS, DELAYS, choose, longitudinal
import numpy as np
import json,math
from types import SimpleNamespace as NS

ROOT=Path('revision/results')
OUT=ROOT/'replay'
T=J.T

def geometry(ego,times=T,curvature=None,delays=DELAYS):
    vel=np.array([s.velocity for s in ego])
    speed=np.linalg.norm(vel,axis=1)
    yaw=np.where(speed>1e-6,np.arctan2(*vel.T),[s.yaw for s in ego])
    fw=np.stack([np.sin(yaw),np.cos(yaw)],1)
    pos=np.array([s.position for s in ego])
    dist=longitudinal(speed,times,delays=delays)
    if curvature is not None:
        angle=dist*np.asarray(curvature)[:,None,None,None]
        mid=yaw[:,None,None,None]+.5*angle
        chord=dist*np.sinc(angle/(2*np.pi))
        xy=pos[:,None,None,None]+chord[...,None]*np.stack((np.sin(mid),np.cos(mid)),-1)
        return xy,yaw[:,None,None,None]+angle
    xy=pos[:,None,None,None]+dist[...,None]*fw[:,None,None,None,:]
    return xy,yaw

def evaluate(part,curvature=None):
    es,os,pred,future=zip(*part)
    xy,cv,probs=map(np.stack,zip(*pred))
    exz,eyaw=geometry(es,curvature=curvature)
    ew,_,el=np.array([s.dimensions for s in es]).T[:,:,None,None]
    w,_,l=np.array([s.dimensions for s in os]).T[:,:,None,None]
    yaw=np.array([s.yaw for s in os])[:,None]
    ox=np.array([s.position for s in os])[:,None]+np.array([s.velocity for s in os])[:,None]*T[None,:,None]
    reach=np.broadcast_to((T**4)[:,None]*np.array([1,0,1]),ox.shape[:-1]+(3,))
    paths=np.concatenate((xy,ox[:,None]),1)
    cov=np.concatenate((cv,reach[:,None]),1)
    out=np.empty(exz.shape[:3])
    for d in range(2):
        for a in range(4):
            if d and not a:
                out[:,d,a]=out[:,0,a]
                continue
            y=eyaw[:,None,None] if curvature is None else eyaw[:,d,a,None]
            h=J.contact(paths,cov,yaw,w,l,exz[:,d,a,None],y,ew,el)
            out[:,d,a]=(h*probs).sum(1).clip(0,1)
    margin=sat_margin(es,os,future,T,curvature)
    return list(zip(out,margin))

def sat_margin(es,os,future,times,curvature=None,delays=DELAYS):
    exz,eyaw=geometry(es,times,curvature,delays)
    ew,_,el=np.array([s.dimensions for s in es]).T[:,:,None,None]
    w,_,l=np.array([s.dimensions for s in os]).T[:,:,None,None]
    # Separating axis test using recorded headings, evaluated independently of forecasts.
    gt=np.array(future)
    dx,dz=np.moveaxis(gt[:,None,None,:,:2]-exz,-1,0)
    b=gt[:,None,None,:,2]
    e=eyaw[:,None,None,None] if curvature is None else eyaw
    c,s=np.abs(np.cos(b-e)),np.abs(np.sin(b-e))
    def sep(y,ww,ll,wt,lt):
        lon=abs(dx*np.sin(y)+dz*np.cos(y))-(ll+lt*c+wt*s)/2
        lat=abs(dx*np.cos(y)-dz*np.sin(y))-(ww+wt*c+lt*s)/2
        return np.maximum(lon,lat)
    margin=np.maximum(sep(e,ew[:,None],el[:,None],w[:,None],l[:,None]),
                      sep(b,w[:,None],l[:,None],ew[:,None],el[:,None]))
    return margin.min(-1)

def run(ds,rid,spec,net,cal):
    dest=OUT/f'{ds}_{rid}.json'
    if dest.exists() and "--reuse" in sys.argv:return
    tr,cur=J.read(ds,rid,{k for _,_,fs in spec for f in fs for k in (f,f+20,f+40,f+60,f+75)})
    ids={}
    for e,start,frames in spec:
        for f in frames:
            pos=cur[f][e].position
            dist=sorted((math.dist(pos,v.position),i) for i,v in cur[f].items() if i!=e)
            ids[e,f]=[i for d,i in dist[:5] if d<=60]
    pred=J.predict(net,ds,tr,cur,sorted({(f,i) for (e,f),p in ids.items() for i in p}),cal)
    entries=[]
    for (e,f),p in ids.items():
        for i in p:
            future=[(*tr[i][k].position,tr[i][k].yaw) if k in tr[i] else (np.nan,)*3 for k in range(f+5,f+76,5)]
            entries.append((cur[f][e],cur[f][i],pred[f,i],future))
    it=iter([v for j in range(0,len(entries),256) for v in evaluate(entries[j:j+256])])
    info={}
    for (e,f),p in ids.items():
        x,g=map(lambda z:np.stack(z,-1),zip(*[next(it) for i in p]))
        result=choose(x)
        top={i:NS(dt=.2,modes=[NS(xy=np.vstack((cur[f][i].position,pred[f,i][0][np.argmax(pred[f,i][2][:-1])])),prob=1.)]) for i in p}
        t,_,gap,_=J.RB.ttc_thw_from_prediction(cur[f][e],top,NS(tracks=tr),f,dt=.2,horizon_s=3.)
        complete=bool(np.isfinite(g).all())
        info[e,f]=dict(frame=f,s_ttc_qtp=J.RB.time_score(t,gap),ours=float(result['risk'][0,0]),
                       pair=x.round(8).tolist(),ids=p,complete=complete,
                       sat=(g<=0).astype(int).tolist() if complete else None,
                       **{k:result[k] for k in ('selected','nominal','minimax','unguarded')})
    cases=[]
    for e,start,frames in spec:
        rows=[info[e,f] for f in frames]
        cases.append(dict(dataset=ds,recording=rid,ego=e,start=start,rows=rows,fps=25,stride=2))
    dest.write_text(json.dumps(dict(cases=cases),allow_nan=False))
    print(dest,len(info),flush=True)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    net=J.PredictorQTP(str(ROOT/'full_37.pt'))
    net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    requested=set(sys.argv[1:])-{"--reuse"}
    for (ds,rid),spec in sorted(J.pool().items()):
        if not requested or ds in requested:run(ds,rid,spec,net,cal)
