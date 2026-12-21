"""Held-out crossing driver who takes back priority after observing ego deceleration.
Only the simulator changes. No new observations, scores or planner parameters."""
from assist4 import *
def simulate(kind,base,pol,delay=18,save=False):
    n=len(base);p=S(**{k:q.to_numpy() for k,q in base.items()})
    cross=kind=='cross';dt=.04;st=initial(0.,p,cross)
    assert (contacts(st)>0).all()
    history=[initial(-j*dt,p,cross) for j in range(19,-1,-1)]
    lag=np.rint(p.lag/dt).astype(int)
    idx=np.arange(n);react=np.zeros((125,n,2))
    brake=np.zeros((n,220));angular=np.zeros_like(brake);a=np.zeros(n)
    go=np.zeros(n,bool)
    live=np.ones(n,bool);stop=np.full(n,125);first=np.zeros((n,6),bool)
    records=[];rear=np.zeros(n);strong=np.zeros(n);effort=np.zeros(n);moved=np.zeros(n,bool)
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
                z=fields(obs,poses,('map' if pol=='basic' else pol) if pol in ['cv','map','basic'] else 'mixed')
                if pol=='assist':z=np.concatenate([z,demand(obs,poses)[None]])
                k=select(z,valid,pol)
            assert valid[np.arange(len(ids)),k].all()
            brake[ids,j+delay:j+delay+10]=B[k,None]
            turning=(k>=4)
            angular[ids[turning],j:j+75]=poses[2][turning,k[turning]]
            moved[ids[turning]]=True
            if save:
                records.append(np.column_stack([ids,np.full(len(ids),j),k,z[0,:,0],z[0,np.arange(len(ids)),k],z[1,np.arange(len(ids)),k],z[2,np.arange(len(ids)),k],select(z,valid,"nopair")]))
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
            go |= live&(t>=.8)&(p.speed-speed>=1.)&(dc>0)&(de>0)
            react[j,:,1]=np.where(need,-np.minimum(6.,w[:,3]**2/np.maximum(2*(dc-3.4),.1)),np.clip(p.cross_v-w[:,3],0.,2.))
            react[j,:,1]=np.where(go,np.clip((p.cross_v-w[:,3])/dt,0.,2.5),react[j,:,1])
        else:
            lead=np.where((x[:,0]>x[:,3])&(abs(y[:,3]-y[:,0])<2.65),0,1)
            follow=idm(v[:,3],v[idx,lead],np.maximum(1.,x[idx,lead]-x[:,3]),p.merge_v)
            react[j,:,1]=np.where((y[:,3]<2.65)|(lead==0),follow,0.)
        if kind=='cutbrake':
            react[j,:,1]=np.where((t>=p.start+p.span*.70)&(t<p.start+p.span*.70+1.2),-4.,react[j,:,1])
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
    if save:
        return trace,np.vstack(records) if records else None
    return pd.DataFrame(dict(case=p.case,kind=kind,policy=pol,delay=delay,stop=stop,hit=~live,ego=first[:,:3].any(1),
        front=first[:,0],rear=first[:,1],other=first[:,2],bg=first[:,3:].any(1),steer=moved,effort=effort,rear_brake=rear,strong=strong,
        switched=go,progress=trace[idx,stop,0,0]/(5*p.speed),success=live&(x[:,0]>=2.5*p.speed)))


if __name__=='__main__':
    seed=978013
    d=cases('cross',1024,seed)
    d['willing']=1
    z=[]
    for pol in ['brake','oldpair','nopair','pair']:
        y=pd.concat([simulate('cross',d.iloc[j:j+96],pol) for j in range(0,len(d),96)])
        z.append(y)
        print(pol,y.hit.sum(),y.success.sum(),y.rear_brake.mean(),flush=True)
    pd.concat(z).to_csv(out/'return4.csv',index=False)
