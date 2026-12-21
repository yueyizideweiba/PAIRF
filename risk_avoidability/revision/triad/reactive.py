"""Three-second paired intervention. Committed ego plan, responsive traffic.
Independent seeds. Vary the neighbors, never use responses to choose an action.
"""
import maneuver as m
from frontier import protect
from decision import select
from interaction import J,ROOT,conditions,lateral,predict,contacts,S,idm,L,W,np,pd
def initial(t,p,cross):
    s=np.zeros((len(p.speed),4,5))
    s[:,:,4]=np.pi/2
    s[:,1,0]=p.fg+L;s[:,2,0]=-p.bg-L
    s[:,:3,2]=np.stack([p.speed,p.speed-p.dv,p.speed+p.db],1)
    if cross:
        s[:,3,0]=p.cx;s[:,3,1]=p.cz;s[:,3,3]=p.cross_v;s[:,3,4]=0.
    else:
        s[:,3,0]=p.merge_x;s[:,3,2]=p.merge_v
        s[:,3,1],s[:,3,3]=lateral(t,p)
        s[:,3,4]=np.arctan2(s[:,3,2],s[:,3,3])
    s[:,:,:2]+=s[:,:,2:4]*t if cross else np.stack([s[:,:,2]*t,np.zeros_like(s[:,:,2])],2)
    return s
def response(p,cross,pose):
    n=len(p.speed);st=initial(0,p,cross)
    assert (contacts(st)>0).all()
    idx=np.arange(n);dt=.04;lag=np.rint(p.lag/dt).astype(int)
    react=np.zeros((75,n,2));trace=[]
    for j in range(75):
        t=j*dt
        x,y,v,w,ang=np.moveaxis(st,-1,0)
        # Choose nearest leader in lateral proximity. Ego remains visible to
        # the follower until their lateral footprints no longer overlap.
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
        acc=np.where((j>=lag)[:,None],react[np.maximum(0,j-lag),idx],0.)
        brake=-p.brake*((t>=p.onset)&(t<p.onset+p.dur))
        ac=np.c_[np.zeros(n),brake,acc[:,0],np.zeros(n) if cross else acc[:,1]]
        vn=np.maximum(0.,v+dt*ac)
        x[:,1:]+=dt*.5*(v[:,1:]+vn[:,1:]);v[:,1:]=vn[:,1:]
        if cross:
            wn=np.maximum(0.,w[:,3]+dt*acc[:,1])
            y[:,3]+=dt*.5*(w[:,3]+wn);w[:,3]=wn
        else:
            y[:,3],w[:,3]=lateral(t+dt,p)
            ang[:,3]=np.arctan2(v[:,3],w[:,3])
        st[:,0,2:4]=(pose[0][:,j]-st[:,0,:2])/dt
        st[:,0,:2]=pose[0][:,j];st[:,0,4]=pose[1][:,j]
        trace.append(st.copy())
    return np.stack(trace,1)
def trial(net,cal,kind,n,seed):
    base=conditions(kind,n,seed);cross=kind=='cross'
    d=lambda b:S(**{k:q.to_numpy() for k,q in b.items()})
    obs=np.stack([initial(-j*.04,d(base),cross) for j in range(19,-1,-1)],1)
    es,os,q=predict(net,cal,obs,'inD' if cross else 'exiD')
    pose=m.poses(es[::3]);xy,ang=pose[:2]
    r,h=[],[]
    for b in range(0,n,24):
        sl=slice(b*3,(b+24)*3)
        items=[(e,o,y,np.zeros((75,3)),0) for e,o,y in zip(es[sl],os[sl],q[sl])]
        data,_=m.transformed(items,pose,np.repeat(np.arange(b,min(b+24,n)),3))
        vals=m.quadrature(data,[[0.,0.]],128,transitions=True)
        for a,f in zip([r,h],vals):a.extend(f[...,0].clip(0,1).reshape(-1,3,2,20))
    r,h=np.array(r),np.array(h)
    W0=(1-(1-r).prod(1)).max(1)
    H=h.max((1,2));G=(r-r[:,:,:,:1]).max((1,2))
    lat=abs(xy[...,1])+abs(np.cos(ang))*L/2+abs(np.sin(ang))*W/2
    # A 7.3 m corridor centered at y=0 (paved, no other lane traffic).
    valid=lat.max((1,3))<=3.65
    assert valid[:,0].all()
    a={'hold':np.zeros(n,dtype=int)}
    for name,mask in [('brake',m.brake),('single',(m.L==0)|(m.B==0)),('full',True),('net',G<=.02),('pair',H<=.02)]:
        a[name]=m.classify(W0,valid&mask)[-1]
    a['bounded']=protect(W0,H,valid)
    a['tiered']=select(W0,H,valid)[-1]
    ans=[]
    for delay in (0,1):
        traces={}
        for key,k in a.items():
            i=np.arange(n)
            traces[key]=response(d(base),cross,[v[i,delay,k] for v in pose[:2]])
            for feedback in (True,False):
                states=traces[key].copy()
                if not feedback:states[:,:,1:]=traces['hold'][:,:,1:]
                hit=(contacts(states.reshape(-1,4,5)).reshape(n,75,6)<=0)
                stop=hit.any(2).argmax(1)
                first=hit[i,stop];pair=first[:,:3]
                if key=='hold':ref=pair.copy()
                ans.append(pd.DataFrame(dict(kind=kind,case=i,seed=seed,policy=key,delay=[.7,1.1][delay],
                 feedback=feedback,a=k,w=W0[i,k],h=H[i,k],hit=first.any(1),ego=pair.any(1),new=(pair&~ref).any(1),
                 steer=m.L[k]!=0,combo=(m.L[k]*m.B[k])!=0,forward=states[:,-1,0,0])))
    return pd.concat(ans)
if __name__=='__main__':
    net=J.PredictorQTP(str(ROOT/'full_37.pt'));net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    a=pd.concat([trial(net,cal,k,384,58173+i) for i,k in enumerate(['merge','cross'])])
    a.to_csv(m.out/'response.csv.gz',index=False)
    print(a.groupby(['feedback','delay','policy'])[['hit','ego','new','steer','combo']].sum())
