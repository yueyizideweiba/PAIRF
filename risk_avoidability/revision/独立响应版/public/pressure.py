"""Independent role stress test. Select the head of a platoon from measured frame zero only."""
import orjson,numpy as np,pandas as pd,gzip,os
from pathlib import Path
B=Path(__file__).parent
def prospects(d):
 obs=d['objects']
 def state(o):
    p=o['position'][0];v=o['velocity'][0]; return p['x'],p['y'],p['z'],v['x'],v['y'],o['length']
 x=np.asarray([state(o) for o in obs]);speed=np.linalg.norm(x[:,3:5],axis=1)
 valid=np.array([o['type']=='vehicle' and bool(o['valid'][0]) for o in obs])&(speed>2)
 if sum(valid)<3:return []
 v=x[valid];ids=np.flatnonzero(valid);spd=speed[valid]
 unit=v[:,3:5]/spd[:,None];delta=v[None,:,:2]-v[:,None,:2]
 f=(delta*unit[:,None,:]).sum(-1);l=(delta*unit[:,None,[1,0]]*np.array([-1.,1.])).sum(-1)
 z=v[:,2];same=(unit@unit.T>.95)&(abs(z[:,None]-z[None,:])<2.5)&(abs(l)<2.25)&(f<-.2)
 gap=-f-.5*(v[:,None,5]+v[None,:,5])
 r=np.where(same,f,-np.inf).argmax(1)
 e=np.arange(len(r));t=r[r]
 ok=same[e,r]&same[r,t]&(ids!=d['metadata']['sdc_track_index'])&(e!=t)
 ok&=(gap[e,r]>.2)&(gap[e,r]<np.minimum(30,spd[r]*2.5))&(gap[r,t]>.2)&(gap[r,t]<np.minimum(30,spd[t]*2.5))
 if not ok.any():return []
 # Five alternatives for the head vehicle, passive follower independently reacts to its leader using IDM.
 rows=[]
 for i in np.where(ok)[0]:
    q=[i,r[i],t[i]];u=spd[q];length=v[q,5]
    first=np.array([0,-gap[i,r[i]],-gap[i,r[i]]-gap[r[i],t[i]]])
    s=np.tile(first,(5,1));vel=np.tile(u,(5,1));risk=np.zeros(5);order=np.zeros(5)
    for step in range(30):
        gap2=s[:,:-1]-s[:,1:];fu=vel[:,1:]
        want=2+np.maximum(0,fu*1.35+fu*(fu-vel[:,:-1])/(2*np.sqrt(2*3)))
        a=np.clip(2*(1-(fu/30)**4-(want/np.maximum(.1,gap2))**2),-6,2)
        a=np.column_stack([np.array([-3,-1.5,0,1,2]) if step<10 else np.zeros(5),a])
        new=np.maximum(0,vel+a*.1)
        s+=(vel+new)*.05;vel=new
        risk=np.maximum(risk,np.clip(1-(s[:,1]-s[:,2])/6,0,1))
        order=np.maximum(order,-a[:,2])
    spread=np.ptp(risk)
    if spread<=.02:continue
    rows.append(dict(ego=int(ids[i]),follower=int(ids[q[1]]),tail=int(ids[q[2]]),v=float(u[0]),vr=float(u[1]),vt=float(u[2]),g1=float(-first[1]),g2=float(first[1]-first[2]),spread=spread,brake_range=np.ptp(order),neutral=risk[2]))
 return rows
if __name__=='__main__':
 pool=pd.read_csv(B/'waymo_pool.csv').query('disjoint and not selected')
 with gzip.open(B/'map_evidence.jsonl.gz','rb') as inp:
    index={t['j']:t for t in map(orjson.loads,inp) if t['j']>=9386}
 chosen=pd.read_csv(B/'waymo_cases.csv').j.to_list();prior={f for j in chosen for f in index[j]['lanes']}
 points=np.array([[index[j][n] for n in ['x','y','z']] for j in chosen])
 def independent(q):
    return not prior.intersection(index[q.j]['lanes']) and np.linalg.norm(points-[q.x,q.y,q.z],axis=1).min()>75
 audit=[]
 for s in pool.itertuples():
    if not independent(s):continue
    d=orjson.loads(gzip.decompress(Path(f'raw/{s.j}.json.gz').read_bytes()))
    rows=prospects(d)
    row=dict(parent=s.j,scenario=s.scenario,orig=s.ego,eligible=len(rows))
    if rows:row.update(max(rows,key=lambda q:q['spread']))
    audit.append(row)
 a=pd.DataFrame(audit);a['selected']=False;chosen=[]
 for q in a.query('eligible>0').sort_values(['spread','parent'],ascending=[False,True]).itertuples():
    if len(chosen)>=32:break
    j=q.parent;t=index[j]
    if prior.intersection(t['lanes']) or np.linalg.norm(points-[t[k] for k in ('x','y','z')],axis=1).min()<=75: continue
    prior.update(t['lanes']);points=np.vstack([points,[t[k] for k in ('x','y','z')]])
    a.loc[q.Index,'selected']=True;chosen.append(j)
 a.to_csv(B/'role_pool.csv',index=False)
 z=a[a.selected].copy();z['j']=np.arange(len(z))+13001;z.to_csv(B/'role_cases.csv',index=False)
 print(len(a),sum(a.eligible>0),len(z),flush=True)
 print(z[['j','parent','orig','ego','follower','tail','spread','neutral']].round(2).to_string(index=False))
