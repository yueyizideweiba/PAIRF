"""Five-second reactive stress test. No generator parameters are supplied to the selector.
Paths use actuator slew, one independent bounded lateral pulse, 0.04 s ticks and a 3 s forecast.
"""
from updated import infer,features,sh,torch,out,np,pd,sys,dev
from reactive import initial, lateral, conditions, contacts, L, W, idm, S
from maneuver import comfort,order,B
from scipy.special import ndtri
from scipy.stats import qmc
from pathlib import Path
T=np.arange(1,76)*.04
root=out/'newloop';root.mkdir(exist_ok=True)
def batch(obs,cross):
    n=len(obs)
    ar=np.concatenate([obs[...,:2],obs[...,4:],np.broadcast_to([W,L],obs.shape[:-1]+(2,)),obs[...,2:4]],-1)
    past=ar[:,:,1:].transpose(0,2,1,3).reshape(-1,20,7)
    rows=ar[:,-1,[[0,2,3],[0,1,3],[0,1,2]]].reshape(-1,3,7)
    j=np.argsort(np.linalg.norm(rows[:,:,:2]-past[:,-1:,:2],axis=-1))
    nb=np.full((n*3,4,7),np.nan)
    ordered=rows[np.arange(n*3)[:,None],j]
    ordered[np.linalg.norm(ordered[:,:,:2]-past[:,-1:,:2],axis=-1)>60]=np.nan
    nb[:,:3]=ordered
    road=sh.box(-500,-3.65,500,5.475 if not cross else 3.65)
    if cross:road=road.union(sh.box(obs[0,-1,3,0]-1.825,-500,obs[0,-1,3,0]+1.825,500)) if n==1 else road
    x,m,R,pos,v=features(past,np.ones(past.shape[:2],bool),nb,'inD' if cross else 'exiD',road)
    if cross and n>1:
        # Intersect the crossing road with each observer's local probes independently.
        d=np.maximum(4,v)[:,None,None]*np.linspace(0,3.5,8)[None,:,None]
        u=np.stack(np.broadcast_arrays(d,np.array([-16,-12,-9,-6,-4,-2,-1,0,1,2,4,6,9,12,16])[None,None]),-1)
        xx=pos[:,None,0]+(u.reshape(len(v),-1,2)@R.transpose(0,2,1))[:,:,0]
        m=np.maximum(m,(abs(xx-obs[:,-1,3,0].repeat(3)[:,None])<=1.825).astype('f'))
    return infer(dict(x=x,m=m,R=R,pos=pos,v=v.astype('f')))
def paths(v,b,yaw,pend,angle,delay):
    # Current speed and brake magnitude, queued future brake setpoints.
    n=len(v);d=delay
    speed=np.empty((n,20,75));a=b.copy();u=v.copy()
    for i in range(d):
        a=a+np.clip(pend[:,i]-a,-.8,.8)
        u=np.maximum(0,u-.04*a)
        speed[:,:,i]=u[:,None]
    j=np.arange(1,76-d)
    br=a[:,None,None]+np.clip(B[:,None]-a[:,None,None],-.8*j,.8*j)
    speed[:,:,d:]=np.maximum(0,u[:,None,None]-.04*br.cumsum(-1))
    lat=np.repeat([0.,1.2,-1.2,2.4,-2.4],4)
    phase=np.minimum(1,j/50.)
    theta=np.repeat(angle[:,:75][:,None],20,1)
    theta[:,:,d:]+=np.clip(lat[:,None]/np.maximum(1,u[:,None,None]),-.32,.32)*np.sin(np.pi*phase)**2
    mid=(theta+np.concatenate([np.broadcast_to(yaw[:,None,None],(n,20,1)),theta[:,:,:-1]],2))*.5
    dist=.02*(speed+np.concatenate([np.broadcast_to(v[:,None,None],(n,20,1)),speed[:,:,:-1]],2))
    X=(dist*np.cos(mid)).cumsum(-1);Y=(dist*np.sin(mid)).cumsum(-1)
    return X,Y,theta
def trajectory(obs,cross,mode):
    st=obs[:,-1];n=len(obs)
    cv=st[:,1:,None,:2]+st[:,1:,None,2:4]*T[:,None]
    if mode=='cv':
        return cv[:,:,None],np.ones((n,3,1))
    xy,cov,p=batch(obs,cross)
    v=st[:,1:,:2].reshape(-1,2)
    # Discrete centers approximate each mode in the online controller.
    g=np.concatenate([v[:,None,None,:]+np.zeros((len(v),8,1,2)),xy],2)
    ix=np.arange(75)//5
    a=((np.arange(75)%5+1)/5)[:,None]
    g=(g[:,:,ix]*(1-a)+g[:,:,ix+1]*a).reshape(n,3,8,75,2)
    weights=p.reshape(n,3,9)
    pred=np.concatenate([g,cv[:,:,None]],2)
    if mode=='map':return pred,weights
    # Explicit motion alternatives for lane entry and continuing transverse motion.
    # Follow the measured lateral direction until the lane axis; never read the future.
    alt=cv.copy()
    if not cross:
        alt[:,2,:,1]=np.maximum(0,alt[:,2,:,1])
        advancing=(st[:,3,3]<-.12)&(st[:,3,1]>0)
        alt[:,2,:,1]=np.where(advancing[:,None],alt[:,2,:,1],st[:,3,None,1])
    acc=(st[:,1:,2]-obs[:,-6,1:,2])/.2
    a0=np.clip(acc,-6,0)
    used=np.minimum(T,st[:,1:,2,None]/np.maximum(1e-4,-a0[:,:,None]))
    slowed=alt.copy()
    slowed[...,0]=st[:,1:,None,0]+st[:,1:,None,2]*used+.5*a0[:,:,None]*used**2
    if not cross:
        # A near-lane car may enter before its measured lateral speed becomes large.
        # Explicit entry branches end at road y=0 under constant and braking motion.
        enter=alt.copy()
        z=st[:,3,1,None]
        end=(1.75*np.sqrt(np.maximum(z/3.65,.2))).clip(.65,1.75)
        s=(T/end).clip(0,1)
        enter[:,2,:,1]=z*(1-s*s*(3-2*s))
        dec=enter.copy()
        tau=np.minimum(np.maximum(0,T-.55),st[:,3,2,None]/3.)
        dec[:,2,:,0]=st[:,3,0,None]+st[:,3,2,None]*(np.minimum(T,.55)+tau)-1.5*tau**2
        weights2=np.concatenate([weights*.25,np.full((n,3,2),.125),np.full((n,3,2),.25)],2)
        return np.concatenate([pred,alt[:,:,None],slowed[:,:,None],enter[:,:,None],dec[:,:,None]],2),weights2
    # Rear response to a slowing leader is unknown. The projected leader is never queried.
    return np.concatenate([pred,alt[:,:,None],slowed[:,:,None]],2),np.concatenate([.5*weights,np.full((n,3,2),.25)],2)
@torch.inference_mode()
def fields(obs,poses,cross,mode):
    st=obs[:,-1]
    g,p=trajectory(obs,cross,mode)
    vv=np.diff(g,axis=3,prepend=np.broadcast_to(st[:,1:,None,None,:2],g[:,:,:,:1].shape))
    angle=np.where(np.linalg.norm(vv,axis=-1)>.01,np.arctan2(vv[...,1],vv[...,0]),np.pi/2-st[:,1:,None,None,4])
    def tensor(x):return torch.as_tensor(x,device=dev,dtype=torch.float32)
    ang=tensor(angle[:,None]);a=tensor(poses[2][:,:,None,None])
    c,s=(a-ang).cos().abs(),(a-ang).sin().abs()
    U=(1+c)*(.5*L)+s*(.5*W);V=(1+c)*(.5*W)+s*(.5*L)
    dx=tensor(g[:,None,...,0])-tensor((poses[0]+st[:,0,None,None,0])[:,:,None,None])
    dy=tensor(g[:,None,...,1])-tensor((poses[1]+st[:,0,None,None,1])[:,:,None,None])
    def sep(h):
        C,D=h.cos(),h.sin()
        return torch.maximum((dx*C+dy*D).abs()-U,(dx*D-dy*C).abs()-V)
    gap=torch.maximum(sep(a),sep(ang)).amin(-1)
    pr=tensor(p[:,None])
    vals=[]
    for delta in [0.,.30]:
        event=gap<=delta
        r=(pr*event).sum(-1)
        h=(pr*(event&~event[:,:1])).sum(-1)
        vals.extend([1-(1-r).prod(-1),h.amax(-1)])
    return torch.stack(vals).cpu().numpy().clip(0,1)
def select(z,valid,kind):
    n=len(z[0]);i=np.arange(n)
    w,h,wp,hp=z
    if kind=='brake':valid=valid&(np.arange(20)<4)
    if kind=='hard':valid=valid&(h<=.02)
    if kind=='hold':return np.zeros(n,int)
    if kind in ('legacy','hard','basic'):
        adm=valid&((w<=.05)&comfort).any(1)[:,None]
        mask=valid&(~adm|comfort)
        W=np.where(mask,w,np.inf)[:,order]
        return order[np.where((W<=.05).any(1),(W<=.05).argmax(1),W.argmin(1))]
    # Recompute the tier with the mean of contact and clearance-band scores.
    w=w+.5*(wp-w);h=h+.5*(hp-h)
    daily=(valid&comfort&(w<=.05)).any(1)
    least=np.where(valid,w,np.inf).min(1)
    cap=np.where(least<=.05,.05,least+.02)
    ok=valid&(~daily[:,None]|comfort)&(w<=cap[:,None])
    effort=(B/6)**2+np.repeat([0.,.25,.25,1.,1.],4)
    cost=w+.008*effort
    if kind!='nopair':cost=cost+h
    sel=order[np.where(ok,cost,np.inf)[:,order].argmin(1)]
    return np.where(w[:,0]<=.05,0,sel)
def simulate(kind,base,pol,delay=18,save=False):
    n=len(base);p=S(**{k:q.to_numpy() for k,q in base.items()})
    cross=kind=='cross';dt=.04;st=initial(0.,p,cross)
    assert (contacts(st)>0).all()
    history=[initial(-j*dt,p,cross) for j in range(19,-1,-1)]
    lag=np.rint(p.lag/dt).astype(int)
    idx=np.arange(n);react=np.zeros((125,n,2))
    brake=np.zeros((n,220));angular=np.zeros_like(brake);a=np.zeros(n)
    live=np.ones(n,bool);stop=np.full(n,125);first=np.zeros((n,6),bool)
    records=[];effort=np.zeros(n);moved=np.zeros(n,bool)
    for j in range(125):
        t=j*dt
        x,y,v,w,ang=np.moveaxis(st,-1,0)
        speed=np.hypot(v[:,0],w[:,0])
        if j%10==0 and j+delay<125 and live.any() and pol!='hold':
            ids=idx[live];obs=np.stack(history[-20:],1)[live]
            poses=paths(speed[live],a[live],np.pi/2-ang[live,0],brake[live,j:j+delay],angular[live,j:j+75],delay)
            Y=poses[1]+y[live,0,None,None]
            lat=abs(Y)+abs(np.sin(poses[2]))*L/2+abs(np.cos(poses[2]))*W/2
            valid=(lat.max(-1)<=3.65)&(~moved[live,None]|(np.arange(20)<4))
            assert valid[:,0].all()
            if pol=='idm':
                near=(x[:,3]>x[:,0])&(abs(y[:,3]-y[:,0])<W)&(x[:,3]<x[:,1])
                lead=np.where(near,3,1)
                b=-idm(v[:,0],v[idx,lead],np.maximum(1.,x[idx,lead]-x[:,0]),p.speed)
                k=np.rint(np.clip(b[live],0,6)/2).astype(int)
                z=np.zeros((4,len(ids),20))
            else:
                z=fields(obs,poses,cross,('map' if pol=='basic' else pol) if pol in ['cv','map','basic'] else 'mixed')
                k=select(z,valid,pol)
            assert valid[np.arange(len(ids)),k].all()
            brake[ids,j+delay:j+delay+10]=B[k,None]
            turning=(k>=4)
            angular[ids[turning],j:j+75]=poses[2][turning,k[turning]]
            moved[ids[turning]]=True
            if save:
                records.append(np.column_stack([ids,np.full(len(ids),j),k,z[0,:,0],z[0,np.arange(len(ids)),k],z[1,np.arange(len(ids)),k],z[2,np.arange(len(ids)),k]]))
        lead=np.where((x[:,0]>x[:,2])&(abs(y[:,0])<W),0,1)
        if not cross:
            near=(y[:,3]<W)&(x[:,3]>x[:,2])&(x[:,3]<x[idx,lead])
            lead[near]=3
        react[j,:,0]=idm(v[:,2],v[idx,lead],np.maximum(1.,x[idx,lead]-x[:,2]),p.speed+p.db)
        if cross:
            de=p.cx-x[:,0];dc=y[:,0]-y[:,3]
            need=(de>-4)&(dc>3.4)&(de/np.maximum(.25,v[:,0])<dc/np.maximum(.25,w[:,3])+.25)&(p.willing>0)
            react[j,:,1]=np.where(need,-np.minimum(6.,w[:,3]**2/np.maximum(2*(dc-3.4),.1)),np.clip(p.cross_v-w[:,3],0.,2.))
        else:
            lead=np.where((x[:,0]>x[:,3])&(abs(y[:,3]-y[:,0])<2.65),0,1)
            follow=idm(v[:,3],v[idx,lead],np.maximum(1.,x[idx,lead]-x[:,3]),p.merge_v)
            react[j,:,1]=np.where((y[:,3]<2.65)|(lead==0),follow,0.)
        aa=np.where((j>=lag)[:,None],react[np.maximum(j-lag,0),idx],0.)
        a+=np.clip(brake[:,j]-a,-.8,.8)
        effort+=a**2*live*dt
        front=-p.brake*((t>=p.onset)&(t<p.onset+p.dur))
        vn=np.maximum(0,v[:,1:]+dt*np.c_[front,aa[:,0],np.zeros(n) if cross else aa[:,1]])
        x[:,1:]+=dt*.5*(v[:,1:]+vn);v[:,1:]=vn
        if cross:
            wn=np.maximum(0.,w[:,3]+dt*aa[:,1]);y[:,3]+=dt*.5*(w[:,3]+wn);w[:,3]=wn
        else:
            y[:,3],w[:,3]=lateral(t+dt,p);ang[:,3]=np.arctan2(v[:,3],w[:,3])
        theta=angular[:,j];mid=(theta+np.pi/2-ang[:,0])/2
        ns=np.maximum(0,speed-dt*a);dist=.5*dt*(speed+ns)
        x[:,0]+=dist*np.cos(mid);y[:,0]+=dist*np.sin(mid)
        v[:,0]=ns*np.cos(theta);w[:,0]=ns*np.sin(theta);ang[:,0]=np.pi/2-theta
        assert np.all((abs(y[:,0])+np.abs(np.sin(theta))*L/2+np.abs(np.cos(theta))*W/2)[live]<=3.650001)
        hit=(contacts(st)<=0)&live[:,None]
        stop[hit.any(1)]=j+1;first|=hit;live&=~hit.any(1)
        history.append(st.copy())
    trace=np.stack(history[19:],1)
    if save:
        return trace,np.vstack(records) if records else None
    return pd.DataFrame(dict(case=p.case,kind=kind,policy=pol,delay=delay,stop=stop,hit=~live,ego=first[:,:3].any(1),
        front=first[:,0],rear=first[:,1],other=first[:,2],bg=first[:,3:].any(1),steer=moved,effort=effort,
        progress=trace[idx,stop,0,0]/(5*p.speed),success=live&(x[:,0]>=2.5*p.speed)))
def generate(kind,n,seed):
    b=conditions(kind,n,seed)
    if seed in (65213,65214,90217,90218):
        rng=np.random.default_rng(seed+1024)
        b['bg']=rng.uniform(6,18,n)
        b['db']=rng.uniform(1.,4.,n)
        b['lag']=rng.choice([.4,1.2],n)
    return b
def run(seed,n,delay,policies):
    for k,kind in enumerate(['merge','cross']):
        base=generate(kind,n,seed+k)
        for pol in policies:
            dst=root/f'{seed}_{n}_{delay}_{kind}_{pol}.csv'
            if dst.exists():continue
            z=pd.concat([simulate(kind,base.iloc[i:i+80],pol,delay) for i in range(0,n,80)])
            z.to_csv(dst,index=False)
            print(seed,kind,pol,*z[['hit','ego','front','rear','other','bg','steer','success']].sum(),round(z.effort.mean(),2),flush=True)
if __name__=='__main__':
    seed,n,delay=map(int,sys.argv[1:4])
    run(seed,n,delay,sys.argv[4:] or ['hold','idm','cv','basic','map','brake','legacy','hard','nopair','pair'])
