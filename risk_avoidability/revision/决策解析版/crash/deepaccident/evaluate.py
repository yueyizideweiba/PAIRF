"""Do not use future contact IDs/labels in prediction. Attach them in evaluation only."""
import json,os,sys
from pathlib import Path
from collections import Counter
import pandas as pd
from method import *
from surface import supported,corners

def gaps(x,y,theta,L,W,X,Y,H,l,w):
    dx=x-X;dy=y-Y
    ca,sa=np.cos(theta),np.sin(theta)
    cb,sb=np.cos(H),np.sin(H)
    c=np.abs(ca*cb+sa*sb);s=np.abs(ca*sb-sa*cb)
    return np.maximum.reduce((np.abs(dx*ca+dy*sa)-.5*(L+l*c+w*s),np.abs(dx*sa-dy*ca)-.5*(W+l*s+w*c),
        np.abs(dx*cb+dy*sb)-.5*(l+L*c+W*s),np.abs(dx*sb-dy*cb)-.5*(w+L*s+W*c)))
def events(d,ego,n0,n1,bodies,z0,L,W):
    # Every actor is re-read from the 10-Hz log, including bodies entering after the prediction.
    neigh=d[(d.id!=ego)&d.f.between(n0,n1)]
    x,y,h=np.moveaxis(bodies[:,(neigh.f-n0).values,:],-1,0)
    gap=gaps(x,y,h,L,W,*[neigh[key].values for key in ('x','y','yaw','L','W')])
    # Same level using current ego footprint and local road grade reconstructed from the map.
    level=z0((neigh.f-n0).values) if callable(z0) else np.full((len(bodies),len(neigh)),z0)
    gap=np.where(np.abs(neigh.z.values[None]-level)<=2.5,gap,np.inf)
    return gap,neigh.id.values,neigh.f.values

def evaluate(d,m,ego,partner,n0,n1,main):
    result=[];audit=[]
    q=d[(d.f==n0)&(d.id==ego)]
    common=dict(uid=m['uid'],name=m['name'],town=m['town'],ego=ego,partner=partner,n0=n0,n1=n1,
          kind=main,scene=m['junction'],direction=m['ego']+'_'+m['other'])
    code='ok'
    hist=d[d.f<=n0]
    eh=hist[hist.id==ego]
    if len(q)!=1 or not all(n in eh.f.values for n in range(n0-3,n0+1)):return dict(**common,code='missing'),[],[]
    e=q.iloc[0]
    if n1>m['last']:return dict(**common,code='end_missing'),[],[]
    s,area,both,paths,pred=predict(hist,ego,m['town'])
    present=supported(area,corners(s[:2],s[2],e.L,e.W)[None])[0]
    if not present:code='start_outside'
    elif not both[0]:code='hold_outside'
    base=d[(d.id==ego)&d.f.between(n0,n1)].sort_values('f')
    if len(base)!=(n1-n0+1):return dict(**common,code='lost_ego'),[],[]
    g0,ids,frames=events(d,ego,n0,n1,base[['x','y','yaw']].values[None],lambda ix:base.z.values[None,ix],e.L,e.W)
    if g0[0,frames==n0].min(initial=1e6)<=0:code='initial_overlap'
    log_hit=bool((g0<=0).any())
    partner_g=g0[0,ids==partner]
    check=dict(**common,code=code,speed=s[5],legal=int(both.sum()),legal_combo=int((both&(ACTIONS[:,0]>0)&(ACTIONS[:,1]!=0)).sum()),log_hit=int(log_hit),
            log_pair=int((partner_g<=0).any()),log_first=frames[g0[0]<=0].min(initial=9999),
            log_gap=partner_g.min(initial=1e5),log_pair_frames=len(partner_g))
    if code!='ok':return check,[],[]
    pick={'hold':0}
    for method in ('brake','steer','separate','direct','full','cv'):
        mode='cv' if method=='cv' else 'network'
        valid=both if method!='separate' else both&((ACTIONS[:,0]==0)|(ACTIONS[:,1]==0))
        pick[method]=int(choose(valid,*pred[mode],method))
        assert both[pick[method]]
    assert pred['network'][0][pick['full']]<=pred['network'][0][pick['direct']]+1e-9
    clock=np.arange(1,n1-n0+1)/10.
    # Integrate once on a 0.02 s grid for the 10 Hz output, aligned to 25 Hz predictions.
    dense=vehicle_paths(s,np.arange(1,(n1-n0)*5+1)*.02)
    from surface import strips
    from scipy.spatial import cKDTree
    road=np.concatenate(list(strips(m['town']).values()))
    xy=road[:,1:3]
    grid=cKDTree(xy)
    for j,delay in enumerate(DELAYS):
        render=dense[j,:,4::5]
        bodies=np.concatenate([np.broadcast_to(s[:3],(len(ACTIONS),1,3)),render],1)
        _,ridx=grid.query(bodies[...,:2])
        z_current=road[ridx,3]
        z_current=z_current-z_current[:,:1]+e.z
        g,ids,frames=events(d,ego,n0,n1,bodies,lambda ix:z_current[:,ix],e.L,e.W)
        plus=supported(area,corners(dense[j,...,:2],dense[j,...,2],e.L,e.W)).all(-1)
        for k in np.flatnonzero(both):
            hit=g[k]<=0
            others=hit&(ids!=partner)
            v=frames[hit].min(initial=9999)
            b,l=ACTIONS[k]
            result0=dict(**common,delay=delay,index=k,b=b,l=l,primary=int(np.any(hit&(ids==partner))),
                other=int(others.any()),hit=int(hit.any()),roadfailed=int(not plus[k]),first=v if v<9999 else None,
                first_id=','.join(map(str,sorted(ids[hit&(frames==v)]))),min_gap=g[k].min(),
                gap_partner=g[k,ids==partner].min(initial=1e5),other_gap=g[k,ids!=partner].min(initial=1e5),
                progress=(bodies[k,-1,:2]-s[:2])@np.array([np.cos(e.yaw),np.sin(e.yaw)]),
                risk=pred['network'][0][k],increment=pred['network'][1][k],cv_risk=pred['cv'][0][k])
            audit.append(result0)
            for method,val in pick.items():
                if val==k:result.append(dict(**result0,method=method))
    return check,result,audit
def read(uid):
    return pd.read_csv('tracks/'+uid+'.csv.gz')
def run(m0,m1):
    term=m0['last'];main='mutual'
    role=m0['roles']
    if 'none' in role:
        if m0['object2']!='pedestrian':return [],[],[]
        main='pedestrian'
    checks=[];results=[];actions=[]
    for m in ([m0] if main=='pedestrian' else [m0,m1]):
        d=read(m['uid'])
        for i,r in enumerate(role):
            if r=='none':continue
            ego=m['ids'][r]
            target=m['ids'][role[1-i]] if role[1-i]!='none' else m0['target2']
            if m==m0:assert {ego,target}=={m['target1'],m['target2']}
            for early in [30,18]:
                check,res,audit=evaluate(d,m,ego,target,term-early,term,main if m==m0 else 'control')
                checks.append(check);results.extend(res);actions.extend(audit)
    return checks,results,actions
def main(offset=0,total=1):
    labels=json.loads(Path('tracks/labels.json').read_text())
    jobs=[m for m in labels if m['uid'].endswith('_a')]
    Path('out').mkdir(exist_ok=True)
    for i,a in enumerate(jobs):
        if i%total!=offset:continue
        c=next(b for b in labels if b['uid']==a['uid'][:-1]+'n')
        print(i,a['uid'],flush=True)
        for outputs,name in zip(run(a,c),['screen','result','actions']):
            if outputs:pd.DataFrame(outputs).to_csv('out/'+name+'_'+str(i)+'.csv',index=False)
if __name__=='__main__':main(*map(int,sys.argv[1:]))
