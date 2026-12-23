"""Replay only one emergency manoeuvre. Planning sees observations up to the execution tick."""
from pathlib import Path
import numpy as np,pandas as pd,json,os,sys
import method as policy
from surface import local,strips,supported,corners
from method import TIMES,ACTIONS,vehicle_paths,forecast,histories
from margin import reserve
from detection import gap
from scipy.spatial import cKDTree
from functools import lru_cache
policy.DELAYS=np.zeros(2) # reaction interval has already elapsed, do not charge it twice
MODES=['record','aeb','brake','single','direct','paired','protected']
@lru_cache(None)
def road_height(town):
    data=np.concatenate(list(strips(town).values()))
    return cKDTree(data[:,1:3]),data[:,3]
def realpath(d,eid,f0,f1):
    e=d[(d.id==eid)&d.f.between(f0,f1)].sort_values('f')
    assert len(e)==f1-f0+1
    return e[['x','y','yaw']].to_numpy(),e.z.to_numpy()
def assess(d,eid,town,f0,f1,s,paths,z):
    e=d[(d.id==eid)&(d.f==f0)].iloc[0];n=f1-f0+1
    q=d[(d.id!=eid)&d.f.between(f0,f1)].sort_values(['f','id'])
    tm=q.f.to_numpy()-f0
    x,y,yaw=paths[:,tm,:].transpose(2,0,1)
    g=gap(x,y,yaw,e.L,e.W,*[q[k].to_numpy() for k in ('x','y','yaw','L','W')])
    g=np.where(np.abs(z[:,tm]-q.z.to_numpy())<=2.5,g,np.inf)
    at=np.where(g<=0,q.f.to_numpy(),9999).min(1,initial=9999)
    hit=np.where((g<=0)&(q.f.to_numpy()==at[:,None]),q.id.to_numpy(),99999999).min(1,initial=99999999)
    return [dict(hit=int(j<9999),at=j if j<9999 else None,object=k if k<99999999 else None,min_gap=h) for j,k,h in zip(at,hit,g.min(1,initial=np.inf))]
def plan(history,eid,town):
    # Re-evaluate the original network and kinematic branches after activation.
    s,area,legal,paths,pred=policy.predict(history,eid,town)
    legal=legal.copy()
    e=history[(history.id==eid)&(history.f==history.f.max())].iloc[0]
    dense=vehicle_paths(s,np.arange(1,151)*.02)[0]
    legal&=supported(area,corners(dense[...,:2],dense[...,2],e.L,e.W)).all(-1)
    g,rear=reserve(history,eid)
    # Four kinematic branches, including recent yaw rate and two speed perturbations.
    severity=.5*(g<=0)+.5*np.clip(1.-g/1.5,0,1)
    kinematic=severity.max(1).mean(0).max(0)
    extra=np.maximum(severity-severity[:,:,:,:1],0.).mean(0).max((0,1))
    F,H=pred['network']
    risk=.7*kinematic+.3*F
    induced=.7*extra+.3*H
    available=legal.copy()
    if rear.any():
        base=g[0,rear]
        available&=(base>=np.minimum(.30,base[:,:,:1])-1e-6).all((0,1))
    # If the straight comparison cannot be evaluated in the road envelope, retain the recorded driver.
    # If a full brake is infeasible, the fixed baseline uses the strongest legal straight brake.
    b,l=ACTIONS.T
    pick={k:-1 for k in MODES}
    if legal[0]:
        pick['aeb']=int(np.argmax(np.where((l==0.)&legal,b,-np.inf)))
        for kind in ['brake','single','direct','paired','protected']:
            valid=available.copy()
            if kind=='single':valid&=(b==0.)|(l==0.)
            if kind=='protected':
                # No steering if the best straight brake meets the original risk budget.
                # Otherwise, reject lateral candidates that introduce an additional CV conflict.
                if np.min(risk[(l==0)&valid])<=.05:valid&=l==0
                else:
                    closest=g[0,:,0,:]
                    safe=(closest>=np.minimum(.30,closest[:,:1])-1e-6).all(0)
                    valid&=safe|(l==0)
            pick[kind]=int(policy.choose(valid,risk,induced,kind))
        for k,v in pick.items():
            if v!=-1:assert legal[v]
    # A zero action means that the emergency layer did not assume control. Keep the log for that method.
    return pick,s,dense,legal,available,risk,induced
def work(row,emergency):
    d=pd.read_csv(('confirm/' if row.split=='test' else '')+'tracks/'+row.uid+'.csv.gz')
    out=[]; candidates=[]
    cache={}
    obs=d[d.id==row.eid].sort_values('f')
    for wait in [7,11,4]:
        eligible=emergency[emergency.wait==wait].sort_values(['t','ttc','threat'])
        f=int(eligible.t.min()) if len(eligible) else int(row.last)
        f1=min(int(row.last),f+30)
        info=dict(split=row.split,uid=row.uid,eid=row.eid,role=row.role,wait=wait,alarm=f-wait if len(eligible) else None,
                  execute=f if len(eligible) else None,until=f1,last=int(row.last),threat=eligible.iloc[0].threat if len(eligible) else None,
                  alert_ttc=eligible.iloc[0].ttc if len(eligible) else None)
        p,z=realpath(d,row.eid,1,f1)
        record=assess(d,row.eid,row.town,1,f1,None,p[None],z[None])[0]
        status='no_execution'
        if len(eligible):
            if f not in cache:
                cache[f]=plan(d[d.f<=f],row.eid,row.town)
            pick,s,dense,legal,available,risk,induced=cache[f]
            status='available' if legal[0] else 'straight_unavailable'
            info.update(speed=s[-1],legal=int(legal.sum()),alertgap=eligible.iloc[0].gap)
            n=f1-f
            grid,h=road_height(row.town)
            query=np.concatenate([np.broadcast_to(s[:3],(len(ACTIONS),1,3)),dense[:,4::5,:]],1)[:,:n+1,:]
            assert len(query[0])==n+1
            heights=h[grid.query(query[...,:2])[1]]
            heights=heights-heights[:,:1]+z[f-1]
            results=assess(d,row.eid,row.town,f,f1,s,query,heights)
            for ix in np.flatnonzero(legal):
                candidates.append(dict(**info,index=ix,selected='|'.join([k for k,v in pick.items() if v==ix]),b=ACTIONS[ix,0],lat=ACTIONS[ix,1],F=risk[ix],H=induced[ix],rear_ok=int(available[ix]),**results[ix]))
        for j in MODES:
            ix=pick[j] if len(eligible) else -1
            result=record if ix<=0 else results[ix]
            b,l=ACTIONS[max(0,ix)]
            out.append(dict(**info,reason=status,strategy=j,index=ix,b=b,lat=l,active=int(ix>0),**result))
    return out,candidates
def run(i,n):
    samples=pd.read_csv('roles.csv').query("reason=='included'")
    warnings=pd.read_csv('warnings.csv')
    records=[];audit=[]
    for j,row in enumerate(samples.itertuples()):
        if j%n!=i:continue
        alarms=warnings[(warnings.uid==row.uid)&(warnings.eid==row.eid)&(warnings.split==row.split)]
        a,b=work(row,alarms);records.extend(a);audit.extend(b)
        print(i,j,row.split,row.uid,row.eid,flush=True)
    pd.DataFrame(records).to_csv(f'events{i}.csv',index=False)
    pd.DataFrame(audit).to_csv(f'choices{i}.csv',index=False)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
