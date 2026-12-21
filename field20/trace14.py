from traffic14 import *
def get_trace(mod,kind,seed,n,i,pols,label):
    frames=[];hist=[];stops=[];world=[]
    b=mod.sample(kind,n,seed).iloc[[i]]
    for p in pols:
        st,cmd=mod.simulate(kind,b,p,save=True)
        g=contacts(st[0])
        j=np.flatnonzero(g.min(1)<=0)
        end=int(j[0]) if len(j) else 125
        frames.append(st[0]);hist.append(g);stops.append(end)
        fn=out/'new'/f'{label}_{kind}_{seed}_{n}_{p}.csv'
        if not fn.exists() and p=='solo':fn=fn.with_name(fn.name.replace('_solo','_ego9'))
        if fn.exists():
            ref=pd.read_csv(fn).iloc[i]
            assert ref.stop==end and ref.hit==bool(len(j)) and ref.RC==bool(g[end,5]<=0)
        print(kind,i,p,end,'cmd',cmd[:,2].astype(int),'terminal xy',st[0,end,:,:2].round(1).tolist(),'min gap',g[:end+1,5].min().round(2),flush=True)
        world.append(cmd)
    np.testing.assert_allclose(np.array(frames)[:,0],np.repeat(frames[0][None,0],len(pols),axis=0))
    np.savez(out/'new'/f'trace_{kind}_{i}.npz',q=frames,g=hist,stop=stops,**dict(zip(pols,world)))
if __name__=='__main__':
 import traffic14
 get_trace(traffic14,'cross',966272,1024,413,['hold','solo14','tier','nop'],'primary')
