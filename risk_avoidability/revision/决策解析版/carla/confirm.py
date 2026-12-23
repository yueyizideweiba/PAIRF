from make import merge,save
import numpy as np
rng=np.random.default_rng(88719)
out={}
for j in range(32):
 rv=rng.uniform
 z=merge(v=rv(12,14.5),d=rv(38,46),dist=rv(14.5,19),speed=rv(10,12),y=rv(18,29),vy=rv(16,19),at=int(rv(34,45)))
 z['delay']=[0]+rng.integers(8,15,5).tolist()
 z['law']=['acc','safe','idm'][j%3]
 out['merge%02d'%j]=z
save('confirm',out)
