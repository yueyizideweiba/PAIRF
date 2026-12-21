"""Estimate the additional braking demand placed on a following vehicle.
Open-loop prediction takes a measured state, never the simulator's response time or desired speed."""
import numpy as np
def demand(obs,poses):
 x,y,ang=poses
 st=obs[:,-1]
 ex=x+st[:,0,0,None,None];ey=y+st[:,0,1,None,None]
 v=np.diff(ex,axis=2,prepend=st[:,0,0,None,None]+np.zeros(ex.shape[:2]+(1,)))/.04
 v=v[:,:,4::5];ex=ex[:,:,4::5];ey=ey[:,:,4::5]
 # Two fixed response delays. 0.2 s steps. Free speed fixed at observed rear speed.
 vals=[]
 for lag in (2,6):
  rx=st[:,2,0,None];u=st[:,2,2,None];free=np.maximum(.5,u)
  old=[np.zeros_like(u)]*lag
  loss=np.zeros(ex.shape[:2])
  for t in range(15):
   gap=ex[:,:,t]-(rx+.2*u)
   target=10+1.5*u+u*(u-v[:,:,t])/np.sqrt(60)
   command=3*(1-(u/free)**4-(target/np.maximum(1,gap))**2)
   follow=(gap>0)&(abs(ey[:,:,t])<1.85)
   old.append(np.clip(np.where(follow,command,3*(1-(u/free)**4)),-6,3))
   nxt=np.maximum(0,u+.2*old[t])
   dv=np.maximum(u-nxt,0)
   loss+=np.maximum(0,dv-dv[:,:1])
   rx=rx+.1*(nxt+u);u=nxt
  vals.append(loss)
 return np.mean(vals,0)
