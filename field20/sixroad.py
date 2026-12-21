"""Six-query model. Systematic subsample of archive, with new reader. No eight-query inference."""
from refresh import *
from recheck import gate,surface
import numpy as np
loc=Path(__file__).parent/'study'/'six'
loc.mkdir(exist_ok=True)
def one(file):
    ds,r,items=file
    path=loc/f'{ds}_{r}.csv'
    if path.exists():return
    area=surface(ds,r)
    cfg=b.C.load_config()
    root=str(Path(cfg['data']['roots'][ds].replace('testdata','highD_inD_exiD_rounD')).resolve())
    net=PredictorQTP('runs/models/qtp.pt',horizon_s=3.,dt=.2,max_hist=12)
    cal=CF.load('runs/models/conformal_qtp.json')
    data=[];preds=[]
    for e,row in items:
        f=row['frame']
        ctx=LA.build_window(ds,r,f,e,history_frames=12,future_frames=75,data_dir=root,config=cfg,require_future=False).online_context()
        st={int(t):ctx.tracks[int(t)][f] for t in ctx.track_ids if f in ctx.tracks.get(int(t),{})}
        E=st[e];near=sorted((math.dist(s.position,E.position),i) for i,s in st.items() if i!=e)
        ids=[i for d,i in near[:5] if d<=60]
        assert len(ids)==row['n_part']
        a=ACS.build_actionset(E,[],PARAMS,HORIZON,DT).u0
        u=ACS.rollout(ACS._pose_of(E),(E.velocity[0],0.,E.velocity[1]),a,HORIZON,DT,PARAMS,dims=E.dimensions)
        u['dt']=DT;u['horizon_s']=3.
        kn=[{},{}];ru={}
        for i in ids:
            o=st[i]
            batch=CF.apply_to_batch(copy.deepcopy(net.predict(replace(ctx,ego_id=i))),cal,group=ds)[0]
            xy=np.array([v.xy for v in batch.modes]);p=np.array([v.prob for v in batch.modes])
            assert len(p)==6
            q,valid=gate(area,o,xy,p)
            if valid is not None:
                preds.append(dict(e=e,f=f,i=i,valid=int(sum(valid)),off0=int(not valid[p.argmax()]),off1=int(not valid[q.argmax()]),mass=p[~valid].sum(),delta=int(q.argmax()!=p.argmax())))
            for j,prob in enumerate((p,q)):
                for mode,wt in zip(batch.modes,prob):mode.prob=float(wt)
                hs,pu=ACS.from_batch(batch,i,o.cls,o.dimensions,DT,15,yaw0=float(o.yaw))
                kn[j][i]=ACS._participant_risk_analytic(u,hs,E.dimensions)['known_hit']
            ru[i]=pu*ACS.unknown_contact_probability(u['poses'],E.dimensions,o.position,o.velocity,o.dimensions,DT,a_max=4.,agent_yaw=o.yaw)['p'] if pu>1e-9 else 0.
        data.append([ds,r,e,f,row['ours'],*[min(1.,ACS._scene_p_hit(h)+max(ru.values())) for h in kn]])
    pd.DataFrame(preds,columns='e f i valid off0 off1 mass delta'.split()).to_csv(path.with_suffix('.pred'),index=False)
    pd.DataFrame(data,columns='ds r e f old raw gated'.split()).to_csv(path,index=False)
    print(ds,r,len(data),flush=True)
if __name__=='__main__':
    from collections import defaultdict
    raw=[c for path in sorted(glob.glob('runs/benchmark/cpool/*.json')) for c in json.load(open(path))['cases'] if len(c['rows'])>=10]
    df=pd.read_csv('revision/paper/study/proxy.csv.gz')
    keys=['ds','r','e','f'];idx=set(df[keys].itertuples(index=False,name=None))
    items=defaultdict(list)
    for c in raw:
        ds,r,e=c['dataset'],c['recording'],c['ego']
        if (ds,r,e,c['rows'][0]['frame']) in idx:
            items[ds,r].extend((e,row) for row in c['rows'][::12])
    with Pool(4,maxtasksperchild=3) as pool:pool.map(one,[(ds,r,v) for (ds,r),v in items.items()],chunksize=1)
