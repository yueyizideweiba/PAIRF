from make import *
import numpy as np
r=np.random.default_rng(203872)
o={}
for scene in ['middle','merge','left','crossing']:
 for j in range(8):
  rv=r.uniform
  if scene=='middle':
   z=case(v=rv(13,15),h=rv(6.5,16),y=rv(18,31),f=rv(18,27),vy=rv(18,22))
  if scene=='merge':
   z=merge(v=rv(12,14),d=rv(39,45),dist=rv(15,19),speed=rv(10,12),y=rv(18,28),vy=rv(16,18),at=int(rv(36,42)))
  if scene=='left':
   z=rollcross(kind='oppL',x=rv(-8,-5),h=rv(35,39),speed=rv(6,8),y=rv(4,10),vy=rv(9,11))
  if scene=='crossing':
   z=rollcross(kind='cross',x=rv(-7,-5),h=rv(34,39),speed=rv(7.5,9),y=rv(-10,-6),vy=rv(10,12))
  z['delay']=[0]+r.integers(8,15,5).tolist()
  z['law']=['acc','safe','idm'][j%3]
  o[f'{scene}{j}']=z
save('frozen',o)
