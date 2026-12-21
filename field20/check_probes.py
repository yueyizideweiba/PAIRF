from road_data import *
def verify(job):
    item,outpath=job
    with np.load(item) as f:
        p=f['pos'];R=f['R'];v=f['v']
        z=(abs(R)<np.finfo(float).eps)&(R!=0)
        q=np.nonzero(z.any(axis=(1,2)))[0]
        ds,idx=item.stem.split('_')[1:]
        changed=0
        if len(q):
            # Use original velocities, since v in the archive is float32.
            frame=raw(ds,int(idx))[0]
            u=f['ids'][q];v=np.linalg.norm(frame.loc[list(map(tuple,u)),['xVelocity','yVelocity']].values,axis=-1)
            dist=np.maximum(4,v)[:,None,None]*np.linspace(0,3.5,8)[None,:,None]
            a=np.stack(np.broadcast_arrays(dist,np.array([-16,-12,-9,-6,-4,-2,-1,0,1,2,4,6,9,12,16])[None,None]),-1)
            probes=p[q,None]+a.reshape(len(q),-1,2)@np.where(z[q],0,R[q]).transpose(0,2,1)
            area=surface(ds,int(idx));sh.prepare(area)
            road=sh.intersects_xy(area,*np.moveaxis(probes,-1,0))
            changed=(road!=f['m'][q]).sum()
        return item.stem,len(v) if not len(q) else len(p),len(q),changed
if __name__=='__main__':
    with Pool(5) as pool:r=pool.map(verify,[(f,root) for f in sorted(root.glob('*.npz'))])
    d=pd.DataFrame(r,columns=['key','n','affected_angle','changes'])
    d.to_csv(out/'probe_precision.csv',index=False)
    print(d.sum(numeric_only=True))
