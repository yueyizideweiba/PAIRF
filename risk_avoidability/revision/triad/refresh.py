"""Reevaluate the 20,804 held observations: only the analytic hold action is needed."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from gate_check import *
from tools.benchmark_risk_methods import ACS,LA,REG,CF,PARAMS,DT,HORIZON
from dataclasses import replace
from experiments.outputs import physical_lrp as PL
import math,copy
def compute(c):
    try:return work(c)
    except Exception as e:raise RuntimeError(str(e)) from e
def work(c):
    cfg=b.C.load_config();ds=c['dataset'];r=c['recording'];e=c['ego']
    root=str(Path(cfg['data']['roots'][ds].replace('testdata','highD_inD_exiD_rounD')).resolve())
    net=PredictorQTP('runs/models/qtp.pt',horizon_s=3.,dt=.2,max_hist=12)
    cal=CF.load('runs/models/conformal_qtp.json')
    out=[];history={}
    for row in c['rows']:
        f=row['frame']
        ctx=LA.build_window(ds,r,f,e,history_frames=12,future_frames=75,data_dir=root,config=cfg,require_future=False).online_context()
        st={int(t):ctx.tracks[int(t)][f] for t in ctx.track_ids if f in ctx.tracks.get(int(t),{})}
        E=st[e];near=sorted((math.dist(s.position,E.position),i) for i,s in st.items() if i!=e)
        ids=[i for d,i in near[:5] if d<=60]
        assert len(ids)==row['n_part']
        B={i:CF.apply_to_batch(copy.deepcopy(net.predict(replace(ctx,ego_id=i))),cal,group=ds)[0] for i in ids+[e]}
        en=PL.compute(ctx,B,dt=DT,lane_aware=True)
        history[f]=float(en.get("lrp_probability") or 0.)
        gate=b.gate_of(history,f)
        a=ACS.build_actionset(E,[],PARAMS,HORIZON,DT).u0
        u=ACS.rollout(E.pose if hasattr(E,'pose') else ACS._pose_of(E),(E.velocity[0],0.,E.velocity[1]),a,HORIZON,DT,PARAMS,dims=E.dimensions)
        u['dt']=DT;u['horizon_s']=3.
        kn={};ru={}
        for i in ids:
            o=st[i]
            hs,pu=ACS.from_batch(B[i],i,o.cls,o.dimensions,DT,15,yaw0=float(o.yaw))
            kn[i]=ACS._participant_risk_analytic(u,hs,E.dimensions)['known_hit']
            ru[i]=pu*ACS.unknown_contact_probability(u['poses'],E.dimensions,o.position,o.velocity,o.dimensions,DT,a_max=4.,agent_yaw=o.yaw)['p'] if pu>1e-9 else 0.
        p0=min(1.,ACS._scene_p_hit(kn)+max(ru.values()))
        out.append([ds,r,e,f,p0,row['ours'],max(ru.values()),history[f],gate['block']])
    print(ds,r,e,len(out),flush=True)
    return out
if __name__=='__main__':
    loc=Path(__file__).resolve().parent/'study'
    raw=[c for path in sorted(glob.glob('runs/benchmark/cpool/*.json')) for c in json.load(open(path))['cases'] if len(c['rows'])>=10]
    df=pd.read_csv('revision/paper/study/proxy.csv.gz')
    keys=['ds','r','e','f'];idx=set(df[keys].itertuples(index=False,name=None))
    raw=[c for c in raw if (c['dataset'],c['recording'],c['ego'],c['rows'][0]['frame']) in idx]
    assert len(raw)==168
    with Pool(9,maxtasksperchild=5) as p:rows=list(p.imap_unordered(compute,raw))
    d=pd.DataFrame(sum(rows,[]),columns=keys+['refresh','archived','ru','gate_p','block'])
    assert set(d[keys].itertuples(index=False,name=None))==idx
    d.to_csv(loc/'fresh.csv.gz',index=False)
    m=d.merge(pd.read_csv(loc/'gate_check.csv.gz'),on=keys,validate='1:1')
    print(len(d),len(m),abs(m.refresh-m.p0).max())
    assert abs(m.refresh-m.p0).max()<1e-6
