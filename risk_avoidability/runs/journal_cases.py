from journal_infer import *
from experiments.outputs import physical_lrp as PL
from experiments.kg_correction import epsilon as EPS,events as EV,temporal_kg as KG
import pickle

def run(net,cal,ds,j,c,ref):
    e,r=c["ego"],c["recording"]
    path=ROOT/f"{ds}_{j}.pkl"
    if path.exists():return
    frames=[s['frame'] for s in c["series"]]
    tr,cur=read(ds,r,range(min(frames),max(frames)+76))
    ids={}
    for f in frames:
        pos=cur[f][e].position
        dist=sorted((math.dist(pos,v.position),i) for i,v in cur[f].items() if i!=e)
        ids[f]=[i for d,i in dist[:5] if d<=60]
    pred=predict(net,ds,tr,cur,[(f,i) for f in frames for i in ids[f]+[e]],cal)
    rows=[]
    eps=.05
    snaps=[]
    now=time.time()
    for f in frames:
        ctx=context(ds,r,e,f,tr,cur)
        ctx.occlusion=NS(first_visible={},geometry=[],status="unavailable")
        b=batches(pred,f,ids[f])
        res=ACS.solve(ctx,b,PARAMS,horizon_s=3.,dt=.2,epsilon=.05,estimator="analytic")
        phys=PL.compute(ctx,batches(pred,f,ids[f]+[e]),dt=.2,lane_aware=True)
        lrp=float(phys["lrp_probability"] or 0)
        snaps.append(KG.build_snapshot(ctx,prediction=b,solver_result=res,lrp=phys))
        snaps=snaps[-5:]
        ev=EV.derive_events(snaps,f)
        eps=max(.01,min(EPS.apply(eps,ev,epsilon_base=.05,dt_s=.08)["epsilon_after"],.05*(1-.2*lrp)))
        actions=[(vars(a.action),a.p_hit,a.known_hit,a.unknown_risk) for a in res.action_risks]
        rows.append(dict(f=f,ids=ids[f],p=res.p_hit0,c=res.p_hit_min_uc,u=res.p_hit_min_ue,
                         phase=res.phase,actions=actions,lrp=lrp,eps=eps,events=[v["type"] for v in ev]))
        if len(rows)==1:
            off=ref.predict(ctx)
            diff=np.max(np.abs(np.array([m.xy for m in off.modes])-pred[f,e][0]))
            print(path,"error",diff,"actions",len(actions),flush=True)
        if len(rows)%40==0:print(path,len(rows),round(time.time()-now,2),flush=True)
    with path.open('wb') as out:pickle.dump(dict(ds=ds,r=r,e=e,tr=tr,pred=pred,rows=rows),out)
    print(path,'done',flush=True)

if __name__=="__main__":
    net=PredictorQTP(CK)
    net.model.to(device)
    ref=PredictorQTP(CK)
    for ds in sys.argv[1:] or DOMAINS:
        for j,c in enumerate(json.load(open("runs/paper/"+ds+".json",encoding="utf8"))["cases"]):
            run(net,CF.load(CAL),ds,j,c,ref)
