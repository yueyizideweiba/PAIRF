from plates5 import *
import ctypes,torch
here=Path(__file__).resolve().parent
store9=here/'study/nine'
def compute(c,k,center,side=24):
    fn=ctypes.CDLL(str(here/'atlas9.so')).render
    fn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]
    xx,yy=np.meshgrid(*[np.arange(-side,side+.1,.25)+r for r in center])
    g=np.vstack((np.array([xx.ravel(),yy.ravel()]).T-c.center,[0,0]))
    a=c.yaw[0,k];U=np.stack([np.sin(a),np.cos(a)],-1)
    allx=[];allh=[]
    for n,i in enumerate(c.ids):
        s=c.data[n,k]
        args=[torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float32) for x in [s,draws(256),U,g,np.empty((75,len(g)),dtype='f')]]
        assert fn(*[v.data_ptr() for v in args],len(g))==0
        e=args[-1].cpu().numpy()
        np.testing.assert_allclose(e[:,-1],instant(c,i,k)[-1],atol=2e-6)
        allh.append(e[:,-1]@weights(75))
        env=np.cumsum(e*weights(75)[:,None],0)/np.cumsum(weights(75))[:,None]
        allx.append(env[:,:-1].reshape(75,*xx.shape))
    heat=np.max(allx,axis=0).astype('f')
    print(c.e,k,c.ids,np.round(allh,4),heat[-1].max(),c.xy[0,k,-1],flush=True)
    np.savez_compressed(store9/f'field_{c.e}_{k}.npz',extent=[xx.min()-.125,xx.max()+.125,yy.min()-.125,yy.max()+.125],heat=heat,scores=allh)
if __name__=='__main__':
    for key,org,k in [(T,[91.5,-31],17),(X,[65,-29],9)]:
        c=current(key)
        for choice in [0,k]:compute(c,choice,org)
