"""Shrinking-horizon feedback test. Reconsider both controls, with a
non-revocable command queue. No future observations in the policy interface.
"""
from reactive import (J, ROOT, L, W, S, np, pd, predict, conditions, initial,
                      response, contacts, m)
from experiments.solver.path_contact import inputs, quadrature
dt=.04
delay=18
revisions=(0,20,40)
policies=['hold','brake','single','full','guard','tiered']
candidates=np.r_[0,m.order+1]
comfort=np.r_[True,m.comfort]
def straight(p):
    n=len(p.speed)
    v=np.broadcast_to(p.speed[:,None],(n,75)).copy()
    return np.stack([np.cumsum(v*dt,axis=1),0*v,v*0+np.pi/2,v,v*0],2)
def plans(previous,t):
    """Slot 0 retains the scheduled future. The other 20 start after 18 ticks.
    Stored state is x, y, heading, forward speed and brake command.
    """
    n=len(previous)
    q=np.repeat(previous[:,None],21,axis=1)
    k=t+delay
    x,y,h,v,b=previous[:,k-1].T[:,:,None,None]
    # Step a bounded brake command; trapezoid rule for speed and distance.
    s=np.arange(1,76-k)
    br=b+np.clip(m.B[:,None]-b,-20*dt*s,20*dt*s)
    prior=np.concatenate([np.broadcast_to(b,(n,20,1)),br[:,:,:-1]],-1)
    speed=np.maximum(0,v-np.cumsum(.5*dt*(br+prior),axis=-1))
    ds=.5*dt*(speed+np.concatenate([np.broadcast_to(v,(n,20,1)),speed[:,:,:-1]],-1))
    dist=np.cumsum(ds,axis=-1)
    span=np.maximum(2*v,.001)
    amp=np.sign(m.L)[:,None]*np.minimum(.32,np.minimum(.12,abs(m.L)[:,None]/np.maximum(v*v,.0001))*span/np.pi)
    angle=h+amp*np.sin(np.pi*np.minimum(1,dist/span))**2
    mid=.5*(angle+np.concatenate([np.broadcast_to(h,(n,20,1)),angle[:,:,:-1]],-1))
    q[:,1:,k:]=np.stack([x+np.cumsum(ds*np.sin(mid),axis=-1),y+np.cumsum(ds*np.cos(mid),axis=-1),angle,speed,br],-1)
    a=q[...,2]
    width=abs(q[...,1])+abs(np.cos(a))*L/2+abs(np.sin(a))*W/2
    valid=width.max(-1)<=3.65
    assert valid[:,0].all()
    return q,valid

def evaluate(net,cal,obs,domain,paths):
    """Predict only from the observed prefix and score until the common end time."""
    es,os,forecast=predict(net,cal,obs,domain)
    # All cars share the dimensions used by the four-car response model.
    vals=[]
    for start in range(0,len(obs),32):
        sl=slice(3*start,3*(start+32))
        u,R=inputs(es[sl],os[sl],forecast[sl])
        p=paths[start:start+32].repeat(3,0)
        T=paths.shape[2]
        s=np.repeat(u[:,:1,:,:T],p.shape[1],axis=1)
        v=np.array([e.velocity for e in es[sl]])
        dist=np.einsum('batx,bxy->baty',p[...,:2]-np.array([e.position for e in es[sl]])[:,None,None],R)
        s[...,0]+=(np.linalg.norm(v,axis=1)[:,None,None]*m.ts[:T]-dist[...,0])[:,:,None]
        s[...,1]-=dist[...,1][:,:,None]
        theta=(p[...,2]-np.arctan2(R[:,0,0],R[:,1,0])[:,None,None])[:,:,None]
        c,d=np.cos(theta),np.sin(theta)
        for i,j in ((0,1),(2,15),(3,6),(5,4)):
            a=s[...,i].copy();b=s[...,j].copy()
            s[...,i]=a*c+b*d;s[...,j]=b*c-a*d
        C,D=abs(s[...,5]),abs(s[...,4])
        for j,z in enumerate(((1+C)*L/2+D*W/2,(1+C)*W/2+D*L/2)*2):
            s[...,7+j]=z
        s[...,12:15]=s[...,7:10]+(u[:,:1,:,:T,12]-u[:,:1,:,:T,7])[...,None]
        v=quadrature(s,[[0.,0.]],128,transitions=True)
        vals.append(np.stack(v,0)[...,0].reshape(2,-1,3,21))
    r,h=np.concatenate(vals,1).clip(0,1)
    return 1-(1-r).prod(1),h.max(1)

def choice(w,h,valid,policy):
    if policy=='hold':return np.zeros(len(w),dtype=int)
    if policy=='brake':valid=valid&np.r_[True,m.brake]
    if policy=='single':valid=valid&np.r_[True,m.brake|(m.B==0)]
    if policy=='guard':valid=valid&(h<=.02)
    j=np.arange(len(w))
    first=valid&(w<=.05)
    allowed=valid&np.where((first&comfort).any(1)[:,None],comfort,True)
    ranked=np.where(allowed,w,np.inf)[:,candidates]
    ref=candidates[np.where(first.any(1),(ranked<=.05).argmax(1),ranked.argmin(1))]
    if policy!='tiered':return ref
    cap=np.where(first.any(1),np.minimum(w[j,ref]+.02,.05),w[j,ref]+.02)
    ok=allowed&(w<=cap[:,None])
    minimum=np.where(ok,h,np.inf).min(1)
    best=candidates[np.where(ok&(h==minimum[:,None]),w,np.inf)[:,candidates].argmin(1)]
    return np.where(h[j,ref]>.02,best,ref)
def simulate(net,cal,kind,n,seed):
    base=conditions(kind,n,seed);cross=kind=='cross'
    p=S(**{k:q.to_numpy() for k,q in base.items()})
    domain='inD' if cross else 'exiD'
    obs=np.stack([initial(-j*dt,p,cross) for j in range(19,-1,-1)],1)
    start=straight(p);q,ok=plans(start,0)
    w,h=evaluate(net,cal,obs,domain,q)
    j=np.arange(n)
    results=[]
    for key in policies:
        action=choice(w,h,ok,key)
        old=q[j,action]
        audit=[action]
        def roll(x):
            return response(p,cross,(x[...,:2],x[...,2]))
        states=roll(old)
        def record(stage):
            hits=contacts(states.reshape(-1,4,5)).reshape(n,75,6)<=0
            first=hits[j,hits.any(2).argmax(1)]
            return pd.DataFrame(dict(kind=kind,case=j,seed=seed,policy=key,stage=stage,hit=first.any(1),
                   ego=first[:,:3].any(1),new=(first[:,:3]&~hold).any(1),forward=states[:,-1,0,0],
                   **{'a'+str(i):v for i,v in enumerate(audit)}))
        if key=='hold':
            z=contacts(states.reshape(-1,4,5)).reshape(n,75,6)<=0
            hold=z[j,z.any(2).argmax(1),:3]
        results.append(record('once'))
        for t in revisions[1:]:
            # No observation from a future tick enters the forecast. Once a
            # pair touches, later changes to that run are prohibited.
            seen=states[:,:t]
            live=(contacts(seen.reshape(-1,4,5)).reshape(n,t,6)>0).all((1,2))
            ids=j[live];a=np.full(n,-1)
            if len(ids) and key!='hold':
                cand,valid=plans(old[ids],t)
                s,y=evaluate(net,cal,seen[ids,-20:],domain,cand[:,:,t:])
                a[ids]=choice(s,y,valid,key)
                old[ids]=cand[np.arange(len(ids)),a[ids]]
                updated=roll(old)
                np.testing.assert_array_equal(updated[:,:t+delay],states[:,:t+delay])
                states=updated
            audit.append(a)
        results.append(record('update'))
        print(kind,key,[g.hit.sum() for g in results[-2:]],flush=True)
    return pd.concat(results,ignore_index=True)
if __name__=='__main__':
    net=J.PredictorQTP(str(ROOT/'full_37.pt'));net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    d=pd.concat([simulate(net,cal,k,192,92931+i) for i,k in enumerate(['merge','cross'])])
    d.to_csv(m.out/'replan.csv.gz',index=False)
    print(d.groupby(['stage','policy'])[['hit','ego','new']].sum())
