"""Rolling 25 Hz observation windows. Never use future samples to obtain features, actors or predictions."""
from updated import *
from experiments.solver.exposure import weights
from experiments.solver.path_contact import draws
from types import SimpleNamespace as NS
import ctypes,sys,time
P=out/'dynamic';P.mkdir(exist_ok=True)
CLIPS={
 'round':('rounD',21,556,555,557,21145,21328,57.6),
 'junction':('inD',15,97,95,96,6728,6865,43.2),
 'merge':('exiD',20,450,442,445,7550,7749,57.6)}
def trajectory(ds,r,lo,hi,ids):
    rawdata,cl,scale=raw(ds,r)
    fps=25
    f=rawdata.index.get_level_values(1).to_numpy()
    arr=rawdata.to_numpy()
    obj=rawdata.index.get_level_values(0).to_numpy()
    idx=rawdata.index.get_indexer(pd.MultiIndex.from_product([ids,range(lo,hi+1)]))
    assert min(idx)>=0
    t=arr[idx].reshape(len(ids),-1,7)
    ix=idx[hi-lo+1:]
    j=ix[:,None]+np.arange(-19,1)
    ok=(j>=0)&(obj[j]==obj[ix,None])
    assert (f[j][ok]==np.broadcast_to(f[ix,None]+np.arange(-19,1),ok.shape)[ok]).all()
    sub=np.flatnonzero((f>=lo)&(f<=hi))
    def loc(i):return np.column_stack((arr[i,:2],f[i]*1000.))
    d,near=cKDTree(loc(sub)).query(loc(ix),k=5,distance_upper_bound=60.)
    assert (d[:,0]==0).all()
    nb=arr[sub[np.minimum(near[:,1:],len(sub)-1)]]
    nb[np.isinf(d[:,1:])]=np.nan
    area=surface(ds,r)
    x,m,R,pos,v=features(arr[j],ok,nb,ds,area)
    preds=iter(zip(*infer(dict(x=x,m=m,R=R,pos=pos,v=v.astype('f')))))
    def state(z,i):
        return NS(position=z[:2],velocity=z[5:],yaw=z[2],dimensions=(z[3],0,z[4]),cls=cl[i],track_id=i)
    es=[state(y,ids[0]) for y in t[0]]
    clouds=[];curves=[];ns=len(es)
    for i,rows in zip(ids[1:],t[1:]):
        os=[state(row,i) for row in rows];qs=[]
        for o in os:
            xy,cov,prob=next(preds)
            prob,_=gate(area,o,xy,prob)
            qs.append((xy,cov,prob))
        u,rot=inputs(es,os,qs)
        clouds.append(u[:,0])
        curves.append(np.stack([xy[np.argmax(w[:8])] for xy,c,w in qs]))
    view=rawdata.iloc[sub].reset_index()
    view['class']=cl.loc[obj[sub]].values
    view.to_csv(P/f'{ds}_{r}_tracks.csv.gz',index=False)
    return t,np.stack(clouds),rot,np.stack(curves),scale
def go(name):
    ds,r,e,a,b,lo,hi,span=CLIPS[name]
    t,s,rot,pred,scale=trajectory(ds,r,lo,hi,[e,a,b])
    if name=='merge':cent=t[0,:,:2]+[0.,1.]
    else:cent=np.broadcast_to([99,-40] if name=='round' else [59.2,-30.7],(hi-lo+1,2))
    xx,yy=np.meshgrid(np.arange(-96,97)*span/192,np.arange(-72,73)*span/192)
    offsets=np.c_[xx.ravel(),yy.ravel()]
    fn=ctypes.CDLL(str(P.parent.parent/'atlas9.so')).render
    fn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]
    w=weights(75)
    h=quadrature(s.transpose(1,0,2,3,4).reshape(-1,1,9,75,16),[[0,0]],256).reshape(-1,2)
    maps=[];history=[];dr=draws(256)
    start=time.time()
    for j in range(hi-lo+1):
        q=s[:,j]
        A=np.tile(rot[j,:,0],(75,1))
        g=np.vstack([offsets+cent[j]-t[0,j,:2],[0,0]])
        layers=[];score=[]
        for src in q:
            args=[torch.as_tensor(np.ascontiguousarray(v),device='cuda',dtype=torch.float32) for v in [src,dr,A,g]]
            y=torch.empty(75,len(g),dtype=torch.float32,device='cuda')
            assert fn(*[v.data_ptr() for v in args],y.data_ptr(),len(g))==0
            x=(torch.tensor(w,device='cuda',dtype=torch.float32)@y).cpu().numpy()
            layers.append(x[:-1].reshape(xx.shape));score.append(x[-1])
        maps.append(np.maximum(*layers))
        history.append(score)
        if j%25==0 or j==hi-lo:
            z=dr
            x=q[...,0,None]+q[...,2,None]*z[:,0]+q[...,3,None]*z[:,1]
            y=q[...,1,None]+q[...,15,None]*z[:,0]+q[...,6,None]*z[:,1]
            c,l=q[...,5,None],q[...,4,None]
            r0=np.maximum.reduce([abs(x)/q[...,7,None],abs(y)/q[...,8,None],abs(x*c+y*l)/q[...,9,None],abs(x*l-y*c)/q[...,10,None]])
            np.testing.assert_allclose(score,(np.exp2(-r0*r0).mean(-1)*q[...,11]).sum(1)@w,atol=3.e-6)
            print(name,j,round(time.time()-start,2),np.round(score,4),h[j].round(4),flush=True)
    m=np.stack(maps)
    assert np.isfinite(m).all() and m.min()>=0 and m.max()<1.00001
    v=np.linalg.norm(t[:,:,5:],axis=-1).T
    np.savez_compressed(P/f'{name}.npz',t=t,center=cent,maps=m,score=history,h=h,v=v,scale=scale,pred=pred)
    pd.DataFrame(np.c_[np.arange(lo,hi+1),v,history,h],columns=['frame',*[f'v_{i}' for i in [e,a,b]],f'E_{a}',f'E_{b}',f'W_{a}',f'W_{b}']).to_csv(P/f'{name}.csv',index=False)
if __name__=='__main__':
    for name in sys.argv[1:]:go(name)

