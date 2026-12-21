"""Recheck sources. State corrections and candidate selection have no access to future frames."""
from maneuver import *
from dataclasses import replace
from multiprocessing import Pool
from experiments.solver.comparison import scores
import os as _os
site=Path(_os.environ.get('PAIR_SITE','/tmp/pair_field_locations'))
work=out/'audited'
work.mkdir(exist_ok=True)
def raw(ds,r):
    folder=Path('highD_inD_exiD_rounD')/(ds+'-dataset')
    if ds=='highD':folder=folder/'highD-dataset-v1.0'
    pre=str(folder/'data'/f'{r:02d}_')
    meta=pd.read_csv(pre+'recordingMeta.csv').iloc[0]
    assert meta.frameRate==25
    cl=pd.read_csv(pre+'tracksMeta.csv').set_index('id' if ds=='highD' else 'trackId')['class'].str.lower()
    if ds=='highD':
        t=pd.read_csv(pre+'tracks.csv',usecols=range(8))
        t=t.rename(columns=dict(id='trackId',width='length',height='width'))
        t['xCenter']=t.x+t.length/2;t['yCenter']=t.y+t.width/2
        t['yaw']=np.arctan2(t.xVelocity,t.yVelocity)
        scale=.40567
    else:
        t=pd.read_csv(pre+'tracks.csv',usecols=range(11))
        t['yaw']=np.deg2rad(90-t.heading)
        scale=meta.orthoPxToMeter*dict(inD=12,rounD=10,exiD=6)[ds]
    return t.set_index(['trackId','frame'])[['xCenter','yCenter','yaw','width','length','xVelocity','yVelocity']],cl,scale
def vet(ds,r,rows):
    df,cl,scale=raw(ds,r)
    source=df.to_numpy()
    table=df.index.get_indexer
    states=[x for e,t,p in rows for x in [p[0][0]]+[o for _,o,*_ in p]]
    key=np.array([(x.track_id,x.frame) for x in states])
    indices=table(pd.MultiIndex.from_arrays(key.T));assert min(indices)>=0
    u=source[indices];cats=cl.loc[key[:,0]].to_numpy(); changed=(cats!=[x.cls for x in states]).sum()
    cache=np.array([[*x.position,x.yaw,x.dimensions[0],x.dimensions[2],*x.velocity] for x in states])
    err=abs(cache-u);err[:,2]=abs(np.angle(np.exp(1j*err[:,2])))
    unknown=(u[:,3:5]<=0).any(1)
    assert np.all(err[:,[0,1,5,6]]<1e-4),err.max(0)
    assert np.all(err[~unknown,3:5]<1e-4),err[~unknown,3:5].max(0)
    fut=[(o,gt) for _,_,p in rows for _,o,_,gt,_ in p]
    a=np.array([[o.track_id,o.frame] for o,_ in fut])
    nxt=table(pd.MultiIndex.from_arrays([a[:,0].repeat(75),(a[:,1,None]+np.arange(1,76)).ravel()]))
    assert min(nxt)>=0
    fe=abs(np.array([g for _,g in fut]).reshape(-1,3)-source[nxt,:3])
    fe[:,2]=abs(np.angle(np.exp(1j*fe[:,2])))
    assert np.max(fe[:,:2])<1.e-4,fe.max(0)
    missing=set(key[unknown,0])
    log=[ds,r,changed,len(states),len(fe),len(missing),unknown.sum(),scale,*err[:,[0,1,2]].max(0),*fe.max(0)]
    # Source headings are axes of the observed box, distinct from velocity directions.
    y=iter(u[:,2]);ct=iter(cats);g=iter(source[nxt,:3].reshape(-1,75,3))
    for j,(e,t,p) in enumerate(rows):
        a=replace(p[0][0],yaw=next(y),cls=next(ct))
        rows[j]=(e,t,[(a,replace(o,yaw=next(y),cls=next(ct)),pr,next(g),k) for _,o,pr,gt,k in p])
    return missing,log
dims={'pedestrian':(.6,.6),'bicycle':(.7,1.8),'motorcycle':(.8,2.)}
def fix(o,missing):
    if o.track_id not in missing:return o
    w,l=dims[o.cls]
    return replace(o,dimensions=(w,o.dimensions[1],l))
def gate(area,o,xy,p):
    q=p.copy()
    use=(getattr(o,"cls",None) is not None and o.cls not in dims and np.linalg.norm(o.velocity)>.5 and sh.intersects_xy(area,*o.position))
    if not use:return q,None
    path=np.concatenate([np.broadcast_to(o.position,(len(xy),1,2)),xy],axis=1)
    ok=sh.covers(area,sh.linestrings(path))
    w=p[:len(ok)]*ok
    if w.sum()>1.e-10 and not ok.all():q[:len(ok)]=w*(p[:len(ok)].sum()/w.sum())
    return q,ok
def filter_rows(ds,r,rows,missing):
    area=surface(ds,r);sh.prepare(area)
    stats=[];sets=[[],[]]
    for e,t,p in rows:
        group=[[],[]]
        assert t['ids']==[o.track_id for _,o,*_ in p]
        for a,o,(xy,cv,prob),gt,k in p:
            o=fix(o,missing)
            q,ok=gate(area,o,xy,prob)
            if ok is not None:
                b=prob[:-1].argmax();c=q[:-1].argmax()
                err=np.linalg.norm(xy-gt[4::5,:2],axis=-1)
                stats.append([e,t['frame'],o.track_id,ok.sum(),int(not ok[b]),int(not ok[c]),b,c,prob[:-1][~ok].sum(),q[:-1][~ok].sum(),*err[[b,c]].mean(1),*err[[b,c],-1],err.mean(1).min(),err[q[:-1]>0].mean(1).min(),int(not sh.covers(area,sh.LineString(np.vstack([o.position,gt[:,:2]]))))])
            for i,weight in enumerate((prob,q)):
                group[i].append((a,o,(xy,cv,weight),gt,k))
        for i in range(2):sets[i].append((e,t,group[i]))
    return sets,pd.DataFrame(stats,columns='e f id valid off0 off1 b c mass0 mass1 ade0 ade1 fde0 fde1 min0 min1 gtoff'.split())
def process(f):
    ds,r,rows=pickle.loads(f.read_bytes());print("start",f.name,flush=True)
    outpath=work/(f.name+'.csv.gz')
    if outpath.exists():return
    missing,log=vet(ds,r,rows)
    sets,t=filter_rows(ds,r,rows,missing)
    t.to_csv(work/(f.name+'.pred.gz'),index=False)
    old=recorded(ds,r) if work.name!="corrected" else None
    def evaluate(rows):
        # Use the identical vehicle motion and map constraints; compare recomputed reference masks.
        return run(ds,r,rows,128)
    base=evaluate(sets[0])
    if old is not None:assert (base[['e','f','action']].values==old[['e','f','action']].values).all()
    fresh=evaluate(sets[1])
    for k in ['hit','new','road','e','f','action']:assert (fresh[k]==base[k]).all()
    for k in ['w','h','g']:fresh[k+'0']=base[k]
    fresh["hold_old"]=old.hit if old is not None else np.nan
    fresh['site']=f.parent==site
    vals=[]
    for j in range(0,len(rows),48):
        sub=sets[1][j:j+48]
        items=[v for e,t,p in sub for v in p]
        es,os,pr,gt,_=zip(*items)
        glr=scores(es,os,pr,'conditional',hold=True)[:,0,0]
        u=inputs(es,os,pr)[0][:,:1].transpose(0,1,3,2,4).reshape(len(items),75,9,1,16)
        peak=quadrature(u,[[0,0]],128)[...,0].clip(0,1)
        n=0
        for e,t,p in sub:
            sl=slice(n,n+len(p));n+=len(p)
            vals.append([1-(1-glr[sl]).prod(),(1-(1-peak[sl]).prod(0)).max()])
    fresh[['glr','peak']]=np.repeat(vals,20,axis=0)
    pd.DataFrame([log],columns='ds r reclass states futures nodim missing scale x y yaw fx fy fyaw'.split()).to_csv(work/(f.name+'.audit'),index=False)
    fresh.to_csv(outpath,index=False)
    print(f.name,log[2:6],len(t),flush=True)
if __name__=='__main__':
    files=sorted(tmp.glob('*_*'))+sorted(site.glob('*_*'))
    with Pool(3) as pool:pool.map(process,files,chunksize=1)
