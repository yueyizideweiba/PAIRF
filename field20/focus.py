from plates import *
def prep(key,i):
    from stable import stabilize,official
    from experiments.solver.exposure import query
    stabilize()
    c=get(key);parts=[p for p in c.parts if p[1].track_id==i]
    org,h=((np.array([64.,-26.]),16) if key==X else (np.array([94.,-34.]),14))
    x,z,g=mesh(org,h,.25)
    u,M=inputs(*zip(*[p[:3] for p in parts]));offset=(g-c.center)@M[0]
    truth=replay_grid(parts,M[0],offset)
    a=official(parts,offset)
    r=quadrature(u[:,:1],offset,128)[0,0].clip(0,1)
    print('grid',i,np.mean(abs(a-truth)),np.mean(abs(r-truth)),(r-a).max(),flush=True)
    np.savez_compressed(m.out/f'focus{i}.npz',x=x,z=z,v=np.stack([truth,a,r]).reshape(3,len(z),len(x)))
    index=c.ids.index(i)
    v=c.data[index:index+1,[0,c.sel if key==X else c.ref]]
    angle=c.yaw[0,[0,c.sel if key==X else c.ref]]
    A=np.stack([np.sin(angle),np.cos(angle)],-1)
    vals=[]
    for j in range(0,len(g),128):
        off=g[j:j+128]-c.center
        s=np.broadcast_to(v,(len(off),*v.shape[1:])).copy()
        s[...,0]-=(off@A.transpose(0,2,1)).transpose(1,0,2)[:,:,None,:]
        s[...,1]-=(off@(A[...,::-1]*[1,-1]).transpose(0,2,1)).transpose(1,0,2)[:,:,None,:]
        h1,ex=query(s,n=128)
        vals.append(np.c_[ex[:,0,0],ex[:,1,0]])
    np.savez_compressed(m.out/f'ex{i}.npz',x=x,z=z,ex=np.concatenate(vals).T.reshape(2,len(z),len(x)))
if __name__=='__main__':
    for k,i in [(T,557),(X,95)]:prep(k,i)
