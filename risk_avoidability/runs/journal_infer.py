"""Fresh manuscript experiment. Batched inference for the existing 14-feature QTP."""
import csv, json, math, sys, time, glob
from collections import defaultdict
from types import SimpleNamespace as NS
from pathlib import Path

import numpy as np
import torch
from scipy.special import erf
import train_qtp_v2
from experiments.prediction.predictor_qtp import PredictorQTP, DOMAINS
from experiments.prediction.graph_builder import _edge_feats, _class_code
from experiments.solver import analytic_contact as AC
from experiments.scene_contract import TrackState
from tools.benchmark_risk_methods import ACS, CF, REG, LA, C, PARAMS, RB
from tools import score_holdout as SH

ROOT=Path("runs/journal")
ROOT.mkdir(exist_ok=True)
CK="runs/models/qtp_motion.pt"
CAL="runs/models/conformal_qtp_motion_95.json"
device="cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(2)
AC._phi=lambda x: .5*(1+erf(x/np.sqrt(2.)))
T=np.arange(1,16)*.2


def read(ds,rid,frames):
    root=REG.resolve_data_dir(ds,C.load_config())
    csvpath=REG._pick(root,rid,"tracks.csv")
    meta=REG._pick(root,rid,"tracksMeta.csv")
    legacy=ds=="highD"
    with open(meta) as f:
        key = "id" if legacy else "trackId"
        classes = {int(r[key]): r["class"].strip().lower() for r in csv.DictReader(f)}
    active={f+i for f in frames for i in range(-19,1)}
    tracks=defaultdict(dict)
    current=defaultdict(dict)
    dims={}
    with open(csvpath) as f:
        columns=f.readline().strip().split(",")
        lookup={k:i for i,k in enumerate(columns)}
        for line in f:
            prefix=line.split(",",3)
            frame=int(prefix[0 if legacy else 2])
            tid=int(prefix[1])
            if frame not in active and tid in dims:
                continue
            row=line.rstrip().split(",")
            if tid not in dims:
                w,l=(float(row[5]),float(row[4])) if legacy else (float(row[lookup["width"]]),float(row[lookup["length"]]))
                dims[tid]=LA._dims_for(dict(cls=classes[tid],width=w or 2.,length=l or 4.5))
            if frame not in active:
                continue
            if legacy:
                x,z=float(row[2])+float(row[4])/2,float(row[3])+float(row[5])/2
                heading=None
            else:
                x,z=float(row[lookup["xCenter"]]),float(row[lookup["yCenter"]])
                heading=float(row[lookup["heading"]])
            vx,vz=float(row[lookup["xVelocity"]]),float(row[lookup["yVelocity"]])
            yaw=LA._yaw_for(dict(vx=vx,vz=vz,heading=heading),"deg")
            lane=row[lookup["laneId"]] if legacy else row[lookup["laneletId"]] if "laneletId" in lookup else None
            state=TrackState(tid,frame,frame/25,(x,z),(vx,vz),(0,0),yaw,dims[tid],classes[tid],lane)
            tracks[tid][frame]=state
            current[frame][tid]=state
    return tracks,current


def context(ds,rid,ego,f,tracks,current):
    seen=set().union(*(current[j].keys() for j in range(f-19,f+1)))
    return NS(dataset=ds,recording_id=rid,ego_id=ego,frame=f,history_frames=tuple(range(f-19,f+1)),
              tracks={i:{j:tracks[i][j] for j in range(f-19,f+1) if j in tracks[i]} for i in sorted(seen)},
              track_ids=tuple(sorted(seen)),fps=25.,map=NS(lanes=[]))


def batch_input(tracks,current,requests):
    n=len(requests)
    nf=np.zeros((n,20,16,14),np.float32)
    mask=np.zeros((n,20,16),bool)
    edge=np.zeros((n,1,15,8),np.float32)
    em=np.zeros((n,1,15),bool)
    idx=np.zeros((n,1,2,15),np.int64)
    idx[:,0,0,:]=np.arange(1,16)
    origin=np.zeros((n,2))
    yaw=np.zeros(n)
    scale=np.zeros(n)
    raw=np.zeros((n,20,16,5))
    for b,(f,tid) in enumerate(requests):
        target=current[f][tid]
        origin[b]=target.position
        yaw[b]=target.yaw
        scale[b]=max(10.,min(250.,max(3.,math.hypot(*target.velocity))*3.6))
        close=sorted((math.dist(v.position,target.position),i) for i,v in current[f].items() if i!=tid)
        for j,i in enumerate([tid]+[i for d,i in close[:15]]):
            tr=tracks[i]
            s=tr[f]
            nf[b,:,j,8:10]=s.dimensions[0]/2,s.dimensions[2]/5
            nf[b,:,j,10+_class_code(s.cls)]=1.
            if j:
                edge[b,0,j-1]=_edge_feats(s,target)[0]
                em[b,0,j-1]=True
            for k in range(20):
                st=tr.get(f-19+k)
                if st is not None:
                    raw[b,k,j]=(*st.position,*st.velocity,st.yaw)
                    mask[b,k,j]=True
    c,s=np.cos(yaw),np.sin(yaw)
    rot=np.stack((c,-s,s,c),1).reshape(n,2,2)
    delta=raw[...,:2]-origin[:,None,None]
    nf[...,:2]=np.einsum("btni,bij->btnj",delta,rot)/scale[:,None,None,None]
    nf[...,2:4]=raw[...,2:4]/scale[:,None,None,None]
    nf[...,4]=np.linalg.norm(raw[...,2:4],axis=-1)/scale[:,None,None]
    rel=(raw[...,4]-yaw[:,None,None]+np.pi)%(2*np.pi)-np.pi
    nf[...,5]=rel
    nf[...,6]=np.cos(rel)
    nf[...,7]=np.sin(rel)
    nf[:,:,0,13]=1
    nf[~mask]=0
    vel=np.einsum("bi,bij->bj",nf[:,-1,0,2:4],rot)
    tensors=[torch.from_numpy(v).to(device) for v in (nf,mask,idx,edge,em,np.zeros(n,np.int64),vel.astype('f'),scale.astype('f'))]
    return tensors,origin,rot,scale


@torch.no_grad()
def predict(net,ds,tracks,current,requests,cal):
    results={}
    scales=np.array([CF.sigma_scale(cal,i,ds) for i in range(15)])
    for start in range(0,len(requests),128):
        group=requests[start:start+128]
        (nf,nm,ei,ef,em,ego,vl,sc),origin,rot,scale=batch_input(tracks,current,group)
        out=net.model(nf,nm,ei,ef,em,ego,ego_vel_local=vl,domain_id=ego+DOMAINS[ds],scale_m=sc)
        q=out["quantiles"].cpu().numpy()
        prob=out["logits"].softmax(-1).cpu().numpy().astype(float)
        xy=np.einsum("bkti,bji->bktj",q[...,1],rot)*scale[:,None,None,None]+origin[:,None,None]
        lim=np.maximum(45,1.3*vl.norm(dim=1).cpu().numpy()*scale)*.2
        for t in range(1,15):
            delta=xy[:,:,t]-xy[:,:,t-1]
            xy[:,:,t]=xy[:,:,t-1]+delta*np.minimum(1.,lim[:,None]/np.maximum(1e-10,np.linalg.norm(delta,axis=-1)))[:,:,None]
        var=(np.maximum(q[...,2]-q[...,0],1e-6)/(2*net.z)*scale[:,None,None,None])**2
        c=rot[:,0,0,None,None]
        s=rot[:,1,0,None,None]
        a,b=var[...,0],var[...,1]
        cov=np.round(np.stack((c*c*a+s*s*b,c*s*(a-b),s*s*a+c*c*b),-1),6)*scales[None,None,:,None]**2
        for i,key in enumerate(group):
            results[key]=(xy[i],cov[i],prob[i])
    return results


def batches(pred,f,ids):
    result={}
    for pid in ids:
        xy,cov,p=pred[f,pid]
        modes=[NS(mode_id=k,xy=tr.tolist(),prob=p[k],sigma_m=np.sqrt(max(1e-8,(c[-1,0]+c[-1,2])/2)),
                  meta={"cov_profile":{"cov":c.tolist()}}) for k,(tr,c) in enumerate(zip(xy,cov))]
        result[pid]=NS(dt=.2,modes=modes,p_unknown=p[-1],checkpoint_id="qtp_motion")
    return result


def contact(xy,cov,yaw,w,l,exz,eyaw,ew,el):
    # Vectorized form of analytic_contact.mode_contact_probability. Last axis is time.
    dx=np.diff(xy,axis=-2,prepend=xy[...,:1,:])
    moving=(dx**2).sum(-1)>1e-12
    yo=np.arctan2(dx[...,0],dx[...,1])
    yo[...,0]=yaw
    for j in range(1,15):
        yo[...,j]=np.where(moving[...,j],yo[...,j],yo[...,j-1])
    c,s=np.cos(eyaw),np.sin(eyaw)
    x,z=np.moveaxis(xy-exz,-1,0)
    dl,dt=x*s+z*c,x*c-z*s
    xx,xz,zz=np.moveaxis(cov,-1,0)
    sl=np.sqrt(np.maximum(1e-8,s*s*xx+2*s*c*xz+c*c*zz))
    st=np.sqrt(np.maximum(1e-8,c*c*xx-2*s*c*xz+s*s*zz))
    rho=(s*c*(xx-zz)+(c*c-s*s)*xz)/(sl*st)
    ca,sa=np.abs(np.cos(yo-eyaw)),np.abs(np.sin(yo-eyaw))
    hl,ht=(el+l*ca+w*sa)/2,(ew+l*sa+w*ca)/2
    valid=(np.abs(dl)<hl+10*sl)&(np.abs(dt)<ht+10*st)
    step=np.zeros_like(dl)
    if valid.any():
        step[valid]=AC._joint_rect_prob(*[np.broadcast_to(a,dl.shape)[valid] for a in (hl,ht,dl,dt,sl,st,rho)])
    blocks=np.maximum.reduceat(step,np.arange(0,15,2),axis=-1)
    return 1-np.prod(np.maximum(1-blocks,1e-12),axis=-1)


def keep(entries):
    out=[]
    for start in range(0,len(entries),512):
        part=entries[start:start+512]
        es,os,pred=zip(*part)
        xy,cv,probs=map(np.stack,zip(*pred))
        pos=np.array([s.position for s in es])
        vel=np.array([s.velocity for s in es])
        exz=pos[:,None,None]+vel[:,None,None]*T[None,None,:,None]
        eyaw=np.array([math.atan2(*s.velocity) if math.hypot(*s.velocity)>1e-6 else s.yaw for s in es])[:,None,None]
        ew,_,el=np.array([s.dimensions for s in es]).T[:,:,None,None]
        w,_,l=np.array([s.dimensions for s in os]).T[:,:,None,None]
        yaw=np.array([s.yaw for s in os])[:,None]
        ox=np.array([s.position for s in os])[:,None]+np.array([s.velocity for s in os])[:,None]*T[None,:,None]
        reach=np.broadcast_to((T**4)[:,None]*np.array([1,0,1]),ox.shape[:-1]+(3,))
        h=contact(np.concatenate((xy,ox[:,None]),1),np.concatenate((cv,reach[:,None]),1),
                  yaw,w,l,exz,eyaw,ew,el)*probs
        out.extend(zip(h[:,:-1].sum(1),h[:,-1]))
    return out


def pool():
    lp=SH._load_labels(["runs/benchmark/labels_pred/*.json"])
    lo=SH._load_labels(["runs/benchmark/labels_onset/*.json"])
    seen=set()
    result=defaultdict(list)
    for path in sorted(glob.glob("runs/benchmark/cpool/*.json")):
        for case in json.load(open(path,encoding="utf8"))["cases"]:
            ds,r,e,start=[case[k] for k in ("dataset","recording","ego","start")]
            key=f"r{r}_{e}"
            if (ds,r,e,start) in seen: continue
            seen.add((ds,r,e,start))
            frames=[i["frame"] for i in case["rows"] if str(i["frame"]) in lp[ds].get(key,{}) and str(i["frame"]) in lo[ds].get(key,{})]
            if len(frames)>=10:
                result[ds,r].append((e,start,frames))
    return result


def main():
    net=PredictorQTP(CK)
    net.model.to(device)
    cal=CF.load(CAL)
    output=ROOT/"benchmark_3s"
    output.mkdir(exist_ok=True)
    for (ds,rid),spec in sorted(pool().items()):
        if sys.argv[1:] and ds not in sys.argv[1:]: continue
        path=output/f"{ds}_{rid}.json"
        if path.exists():continue
        now=time.time()
        tracks,current=read(ds,rid,{f for _,_,frames in spec for f in frames})
        pids={}
        for e,_,frames in spec:
            for f in frames:
                pos=current[f][e].position
                dist=sorted((math.dist(pos,v.position),i) for i,v in current[f].items() if i!=e)
                pids[e,f]=[i for d,i in dist[:5] if d<=60]
        pred=predict(net,ds,tracks,current,sorted({(f,i) for (e,f),ids in pids.items() for i in ids}),cal)
        risk=iter(keep([(current[f][e],current[f][i],pred[f,i]) for (e,f),ids in pids.items() for i in ids]))
        cases=[]
        for e,start,frames in spec:
            rows=[]
            for f in frames:
                ids=pids[e,f]
                assert ids
                h=np.array([next(risk) for i in ids])
                score=min(1.,1-np.prod(1-h[:,0])+max(h[:,1]))
                est=current[f][e]
                others=[current[f][i] for i in ids]
                base=RB.all_baselines(est,others,[tracks[e][j] for j in range(f-4,f+1) if j in tracks[e]],25.)
                # Match a 0..3 s grid for both TTC branches. QTP starts at +0.2 s.
                top={i:NS(dt=.2,modes=[NS(xy=np.vstack((current[f][i].position,
                        pred[f,i][0][np.argmax(pred[f,i][2][:-1])])),prob=1.)]) for i in ids}
                t,u,g,gf=RB.ttc_thw_from_prediction(est,top,NS(tracks=tracks),f,dt=.2,horizon_s=3.)
                tc,gc=RB.ttc_2d(est,others,horizon_s=3.,dt=.2)
                base["s_ttc_5s"]=base["s_ttc"]
                base["s_ttc"]=RB.time_score(tc,gc)
                row={k:round(float(v),6) for k,v in base.items() if k.startswith("s_")}
                row.update(ours=round(float(score),6),s_ttc_qtp=round(RB.time_score(t,g),6),
                           s_thw_qtp=round(RB.time_score(u,gf),6),frame=f,n_part=len(ids))
                if not rows:
                    ctx=context(ds,rid,e,f,tracks,current)
                    official=ACS.solve(ctx,batches(pred,f,ids),PARAMS,horizon_s=3.,dt=.2,epsilon=.05,estimator="analytic")
                    row["check"]=abs(official.p_hit0-score)
                    assert row["check"]<1e-6,row
                rows.append(row)
            cases.append(dict(dataset=ds,recording=rid,ego=e,start=start,rows=rows,fps=25,stride=2))
        path.write_text(json.dumps(dict(cases=cases)),encoding="utf8")
        print(path,len(pids),round(time.time()-now,1),flush=True)


if __name__=="__main__":
    main()
