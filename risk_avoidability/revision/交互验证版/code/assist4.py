"""Unknown driver responses. All policies receive state histories, never generator labels."""
import loop as sim
from loop import *
from burden4 import demand
from conditional import projected_rear
@torch.inference_mode()
def fields(obs,poses,mode):

    st=obs[:,-1]
    # Infer geometry solely from observed heading, never from the scenario identifier.
    vertical=abs(np.cos(st[:,3,4]))>.707
    g=np.zeros((len(st),3,13,75,2))
    p=np.zeros((len(st),3,13))
    for k in (False,True):
        keep=vertical==k
        if not keep.any():continue
        a,b=sim.trajectory(obs[keep],k,mode)
        g[keep,:,:b.shape[-1]]=a
        p[keep,:,:b.shape[-1]]=b
    vv=np.diff(g,axis=3,prepend=np.broadcast_to(st[:,1:,None,None,:2],g[:,:,:,:1].shape))
    angle=np.where(np.linalg.norm(vv,axis=-1)>.01,np.arctan2(vv[...,1],vv[...,0]),np.pi/2-st[:,1:,None,None,4])
    def tensor(x):return torch.as_tensor(x,device=dev,dtype=torch.float32)
    ang=tensor(angle[:,None]);a=tensor(poses[2][:,:,None,None])
    c,s=(a-ang).cos().abs(),(a-ang).sin().abs()
    u=(1+c)*(.5*L)+s*(.5*W);v=(1+c)*(.5*W)+s*(.5*L)
    dx=tensor(g[:,None,...,0])-tensor((poses[0]+st[:,0,None,None,0])[:,:,None,None])
    dy=tensor(g[:,None,...,1])-tensor((poses[1]+st[:,0,None,None,1])[:,:,None,None])
    def sep(h):
        C,D=h.cos(),h.sin()
        return torch.maximum((dx*C+dy*D).abs()-u,(dx*D-dy*C).abs()-v)
    gap=torch.maximum(sep(a),sep(ang)).amin(-1)
    resp=tensor(projected_rear(st,poses))
    pr=tensor(p[:,None]);vals=[]
    # use shared clearance thresholds over the same branches (a contact atom and a uniform band)
    for fun in [lambda d:(d<=0.).float(),lambda d:(1.-d/1.5).clamp(0,1),lambda d:(d<=.30).float()]:
        q=fun(gap);ev=fun(resp)
        r=(pr*q).sum(-1);h=(pr*(q-q[:,:1]).clamp_min(0)).sum(-1)
        r[:,:,1]=.1*r[:,:,1]+.45*ev.sum(-1)
        h[:,:,1]=.1*h[:,:,1]+.45*(ev-ev[:,:1]).clamp_min(0).sum(-1)
        vals.extend([1-(1-r).prod(-1),h.amax(-1)])
    return torch.stack(vals).cpu().numpy().clip(0,1)
def select(z,valid,pol):
    if pol.startswith('old'):return sim.select(z[[0,1,4,5]],valid,pol[3:])
    if pol=='assist':
        v=z[:4].copy()
        v[1]+=z[-1]*.02
        return sim.select(v,valid,'pair')
    return sim.select(z[:4],valid,pol)
def simulate(kind,base,pol,delay=18,save=False):
    n=len(base);p=S(**{k:q.to_numpy() for k,q in base.items()})
    cross=kind=='cross';dt=.04;st=initial(0.,p,cross)
    assert (contacts(st)>0).all()
    history=[initial(-j*dt,p,cross) for j in range(19,-1,-1)]
    lag=np.rint(p.lag/dt).astype(int)
    idx=np.arange(n);react=np.zeros((125,n,2))
    brake=np.zeros((n,220));angular=np.zeros_like(brake);a=np.zeros(n)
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
            react[j,:,1]=np.where(need,-np.minimum(6.,w[:,3]**2/np.maximum(2*(dc-3.4),.1)),np.clip(p.cross_v-w[:,3],0.,2.))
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
        progress=trace[idx,stop,0,0]/(5*p.speed),success=live&(x[:,0]>=2.5*p.speed)))

def cases(kind,n,seed):
    d=conditions('cross' if kind=='cross' else 'merge',n,seed)
    if kind=='abort':
        d['start']=np.maximum(0,d.start);d['span']+=1.2
    # Independent runs alternate nominal and stressed follower states. No label sent to policy.
    if seed>=930000:
        sel=d.index%2==1
        rng=np.random.default_rng(seed+315)
        d.loc[sel,'bg']=rng.uniform(6,18,sel.sum())
        d.loc[sel,'db']=rng.uniform(1.,4.,sel.sum())
        d.loc[sel,'lag']=rng.choice([.4,1.2],sel.sum())
    return d
def run(kind,n,seed,pol):
    b=cases(kind,n,seed)
    dst=out/'assist4';dst.mkdir(exist_ok=True)
    f=dst/f'{seed}_{kind}_{n}_{pol}.csv'
    if not f.exists():
        z=pd.concat([simulate(kind,b.iloc[i:i+96],pol) for i in range(0,n,96)])
        z.to_csv(f,index=False)
    z=pd.read_csv(f)
    print(kind,seed,pol,*z[['hit','ego','front','rear','other','bg','steer','success']].sum(),round(z.effort.mean(),2),round(z.progress.mean(),3),round(z.rear_brake.mean(),3),round(z.strong.mean(),3),flush=True)
if __name__=='__main__':
    for j,kind in enumerate(sys.argv[3].split(',')):
        for pol in sys.argv[4:]:run(kind,int(sys.argv[1]),int(sys.argv[2])+j,pol)
