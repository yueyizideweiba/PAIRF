from model17 import *
from model15c import control15
def simulate(kind,base,pol,delay=18,save=False):
    selector=control17 if pol.startswith('renew17') else control15
    n=len(base);p=S(**{k:q.to_numpy() for k,q in base.items()})
    cross=kind in ('cross','resume','hesitate','yieldlate','timid','signal','restart');dt=.04;st=initial(0.,p,cross)
    assert (contacts(st)>0).all()
    history=[initial(-j*dt,p,cross) for j in range(19,-1,-1)]
    lag=np.rint(p.lag/dt).astype(int)
    idx=np.arange(n);react=np.zeros((125,n,2))
    brake=np.zeros((n,220));angular=np.zeros_like(brake);a=np.zeros(n)
    go=np.zeros(n,bool)
    live=np.ones(n,bool);stop=np.full(n,125);first=np.zeros((n,6),bool)
    logdata=[];records=[];rear=np.zeros(n);strong=np.zeros(n);effort=np.zeros(n);moved=np.zeros(n,bool)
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
            k,log=selector(obs,poses,valid,pol,np.stack(history[19:],1)[live])
            logdata.append(np.column_stack([ids,np.full(len(ids),j),k,log]))
            assert valid[np.arange(len(ids)),k].all()
            brake[ids,j+delay:j+delay+10]=B[k,None]
            turning=(k>=4)
            angular[ids[turning],j:j+75]=poses[2][turning,k[turning]]
            moved[ids[turning]]=True
        lead=np.where((x[:,0]>x[:,2])&(abs(y[:,0])<W),0,1)
        if not cross:
            near=(y[:,3]<W)&(x[:,3]>x[:,2])&(x[:,3]<x[idx,lead])
            lead[near]=3
        react[j,:,0]=idm(v[:,2],v[idx,lead],np.maximum(1.,x[idx,lead]-x[:,2]),p.speed+p.db)
        if cross:
            de=p.cx-x[:,0];dc=y[:,0]-y[:,3]
            need=(de>-4)&(dc>3.4)&(de/np.maximum(.25,v[:,0])<dc/np.maximum(.25,w[:,3])+.25)&(p.willing>0)
            # Relinquish priority for at least 0.8 s, then take the gap when
            # the ego slows by 1 m/s; resume at up to +2.5 m/s^2 (delayed).
            go |= (kind=="resume")&live&(t>=.8)&(p.speed-speed>=1.)&(dc>0)&(de>0)
            react[j,:,1]=np.where(need,-np.minimum(6.,w[:,3]**2/np.maximum(2*(dc-3.4),.1)),np.clip(p.cross_v-w[:,3],0.,2.))
            react[j,:,1]=np.where(go,np.clip((p.cross_v-w[:,3])/dt,0.,2.5),react[j,:,1])
        else:
            lead=np.where((x[:,0]>x[:,3])&(abs(y[:,3]-y[:,0])<2.65),0,1)
            follow=idm(v[:,3],v[idx,lead],np.maximum(1.,x[idx,lead]-x[:,3]),p.merge_v)
            react[j,:,1]=np.where((y[:,3]<2.65)|(lead==0),follow,0.)
        if kind=='cutbrake':
            react[j,:,1]=np.where((t>=p.start+p.span*.70)&(t<p.start+p.span*.70+1.2),-4.,react[j,:,1])
        if kind=="hesitate":
            # The other driver slows on initial approach, then commits independent of ego.
            react[j,:,1]=np.where((dc>0)&(t<1.12),-2.5,np.clip((p.cross_v-w[:,3])/.25,0.,2.8))
        if kind=="yieldlate":
            # Approximate a late yield if ego occupies the conflict zone.
            react[j,:,1]=np.where((de>-2.5)&(dc>3.3)&(de/np.maximum(1.,speed)<1.5),-5.,np.clip((p.cross_v-w[:,3])/.5,0.,1.5))
        if kind=="timid":
            # Interrupted approach, resumption time varies with visibility and distance to the conflict area.
            react[j,:,1]=np.where((dc>4)&(t<.55+.8*p.lag),-3.,np.clip((p.cross_v-w[:,3])/.75,0.,1.7))
        if kind=="signal":
            # Yield when the ego is still approaching, release after its speed drops below 70%.
            react[j,:,1]=np.where((dc>2.8)&(de>-3)&(speed>.7*p.speed)&(de/np.maximum(1.,speed)<2.),-4.,np.clip((p.cross_v-w[:,3])/.6,0.,2.4))
        if kind=="restart":
            # Unknown to the planner: the driver waits for a gap. Once committed, an
            # observed acceleration by the following car can still trigger a second yield.
            optimistic=de/np.maximum(speed,.5)>dc/np.maximum(w[:,3],.5)+p.gap
            go |= live & ((de<-3.5)|(t>p.wait)&(optimistic|(speed<1.5)))
            dr=p.cx-x[:,2]
            danger=(dr>0)&(dr/np.maximum(v[:,2],.5)<dc/np.maximum(w[:,3],.5)+p.gap)&(dr/np.maximum(v[:,2],.5)<2.4)
            slow=np.maximum(-p.limit,-w[:,3]**2/np.maximum(.25,2*(dc-3.5)))
            react[j,:,1]=np.where((dc>3.5)&(~go|danger),slow,np.clip((p.cross_v-w[:,3])/.6,0.,2.6))
        aa=np.where((j>=lag)[:,None],react[np.maximum(j-lag,0),idx],0.)
        a+=np.clip(brake[:,j]-a,-.8,.8)
        effort+=a**2*live*dt
        front=-p.brake*((t>=p.onset)&(t<p.onset+p.dur))
        vn=np.maximum(0,v[:,1:]+dt*np.c_[front,aa[:,0],np.zeros(n) if cross else aa[:,1]])
        drop=np.maximum(0,v[:,2]-vn[:,1])
        rear+=live*drop
        strong+=live*(drop>=.04*4.-1e-8)*.04
        x[:,1:]+=dt*.5*(v[:,1:]+vn);v[:,1:]=vn
        if cross:
            wn=np.maximum(0.,w[:,3]+dt*aa[:,1]);y[:,3]+=dt*.5*(w[:,3]+wn);w[:,3]=wn
        else:
            y[:,3],w[:,3]=lateral(t+dt,p)
            if kind=='abort':
                u=np.clip((t+dt-p.start)/p.span,0.,1.)
                y[:,3]=3.65-2.25*np.sin(np.pi*u)**2
                w[:,3]=-2.25*np.pi/p.span*np.sin(2*np.pi*u)
            ang[:,3]=np.arctan2(v[:,3],w[:,3])
        theta=angular[:,j];mid=(theta+np.pi/2-ang[:,0])/2
        ns=np.maximum(0,speed-dt*a);dist=.5*dt*(speed+ns)
        x[:,0]+=dist*np.cos(mid);y[:,0]+=dist*np.sin(mid)
        v[:,0]=ns*np.cos(theta);w[:,0]=ns*np.sin(theta);ang[:,0]=np.pi/2-theta
        assert np.all((abs(y[:,0])+np.abs(np.sin(theta))*L/2+np.abs(np.cos(theta))*W/2)[live]<=3.650001)
        hit=(contacts(st)<=0)&live[:,None]
        stop[hit.any(1)]=j+1;first|=hit;live&=~hit.any(1)
        history.append(st.copy())
    trace=np.stack(history[19:],1)
    log=np.concatenate(logdata) if logdata else np.empty((0,11))
    if save:return trace,log
    delta=np.bincount(log[:,0].astype(int),weights=log[:,2]!=log[:,4],minlength=n)
    orig=np.bincount(log[:,0].astype(int),weights=log[:,2]!=log[:,3],minlength=n)
    return pd.DataFrame(dict(case=p.case,kind=kind,policy=pol,delay=delay,stop=stop,hit=~live,ego=first[:,:3].any(1),
        front=first[:,0],rear=first[:,1],other=first[:,2],bg=first[:,3:].any(1),steer=moved,effort=effort,rear_brake=rear,strong=strong,
        FR=first[:,3],FC=first[:,4],RC=first[:,5],changed=delta,orig=orig,switched=go,progress=trace[idx,stop,0,0]/(5*p.speed),success=live&(x[:,0]>=2.5*p.speed)))



def sample(kind,n,seed):
    d=cases('cross' if kind in ['resume','hesitate','yieldlate','timid','signal','restart'] else kind,n,seed)
    if kind=='resume':d.willing=1
    if kind=='restart':
        rng=np.random.default_rng(seed+201)
        d['gap']=rng.uniform(.2,1.2,n)
        d['wait']=rng.uniform(.15,1.8,n)
        d['limit']=rng.uniform(3.5,6.,n)
    return d
def job(label,kind,n,seed,pol):
    dest=out/'x17';dest.mkdir(exist_ok=True)
    path=dest/f'{label}_{kind}_{seed}_{n}_{pol}.csv'
    if not path.exists():
        d=sample(kind,n,seed)
        result=pd.concat([simulate(kind,d.iloc[j:j+192],pol) for j in range(0,n,192)])
        result.to_csv(path,index=False)
    q=pd.read_csv(path)
    print(label,kind,pol,len(q),q.hit.sum(),q.ego.sum(),q.bg.sum(),q.success.sum(),round(q.rear_brake.mean(),3),q.changed.gt(0).sum(),flush=True)
if __name__=='__main__':
    tag,kinds,seed,n=sys.argv[1:5]
    for t,kind in enumerate(kinds.split(',')):
        for pol in sys.argv[5:]:job(tag,kind,int(n),int(seed)+t,pol)
