from experiments.solver.pairf_reselection import reselect
import numpy as np
from reserve21 import rank
rng=np.random.default_rng(60717)
for m,b in [(20,16),(28,30)]:
 n=128
 c=.008*((np.arange(m)%4/3)**2+np.repeat([0,.25,.25,1,1,1,1],4)[:m])
 mild=(np.arange(m)<12)&(np.arange(m)%4<2)
 order=np.r_[np.argsort(np.tile(np.arange(4)**2*4,5)+np.repeat(np.array([0,1.8,-1.8,3.5,-3.5])**2,4),kind='stable'),np.arange(20,m)]
 for trial in range(12):
    F=rng.random((n,m))*.08
    F[:32,:]+=.05
    valid=rng.random((n,m))>.1;valid[:,0]=True
    e=rng.choice([0.,.23,.4,.48,1.],(n,b,m,6),p=[.93,.045,.01,.01,.005])
    h=e[:,:,:1,:].copy()
    w=rng.random((n,b));w/=w.sum(1,keepdims=True)
    for mode,suffix in [('tail',''),('without','plain'),('direct','raw'),('ego','solo')]:
        result=reselect(F,e,h,w,valid,mild,c,np.arange(m)>=4,priority=order,mode=mode)
        k,log=rank(F,e,h,w,valid,c,mild,order,'bufferreserve'+suffix)
        np.testing.assert_array_equal(result.chosen,k);np.testing.assert_array_equal(result.ego,log[:,0])
print('12288 randomized selections match the frozen research implementation')
