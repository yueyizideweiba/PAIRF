"""Risk and positive paired near-contact increment on the same PDM rollouts.
No scenario tag, recorded future, reward history or traffic model is passed to score()."""
import numpy as np
def score(xy,t,e,b):
 # prepend a constant-velocity reference, local tangent with yaw fallback at rest
 xy=np.concatenate([(e[:2]+t[:,None]*e[2:4])[None],xy])
 delta=np.diff(xy,axis=1,prepend=np.broadcast_to(e[:2],xy[:,:1].shape))
 a=np.where(np.linalg.norm(delta,axis=-1)>.015,np.arctan2(delta[...,1],delta[...,0]),e[4])[:,None,None,:]
 b=b[None,:,None,None,:]
 theta=b[...,4]
 # same 3 motion hypotheses under every maneuver
 vel=np.hypot(b[...,2],b[...,3])
 acc=np.array([0.,-3.,1.2])[None,None,:,None]*(vel>.5)
 tau=np.minimum(t,np.where(acc<0,vel/3.,np.inf))
 length=vel*tau+.5*acc*tau**2
 dx=b[...,0]+length*np.cos(theta)-xy[:,None,None,:,0]
 dy=b[...,1]+length*np.sin(theta)-xy[:,None,None,:,1]
 c=np.abs(np.cos(a-theta));s=np.abs(np.sin(a-theta))
 def gap(yaw,l,w,L,W):
  p,q=np.cos(yaw),np.sin(yaw)
  return np.maximum(abs(dx*p+dy*q)-.5*(l+c*L+s*W),abs(dx*q-dy*p)-.5*(w+c*W+s*L))
 g=np.maximum(gap(a,e[5],e[6],b[...,5],b[...,6]),gap(theta,b[...,5],b[...,6],e[5],e[6])).min(-1)
 # shared random clearance D ~ U[0,1.5 m] and 50% point mass at D=0.
 q=.5*(g<=0)+.5*np.clip(1-g/1.5,0,1)
 weights=np.array([.5,.25,.25])
 F=1-(1-q@weights).prod(-1)
 H=(np.maximum(0,q[1:]-q[:1])@weights).max(-1)
 return F[1:],H
def decide(p,state,k,t,obs,method):
 action=p.plan(t,obs,extract_trajectories=True,apply_result=False)
 costs=p._last_trajectory_costs;xy=p._last_trajectory_proposals
 # recover proposal indices (ties included) using the unsorted copy returned by recorder
 ids=p.order4
 e=state[k];d=np.linalg.norm(state[:,:2]-e[:2],axis=-1)
 b=state[(d<70)&(np.arange(len(d))!=k)&(state[:,10]==0)&(abs(state[:,7]-e[7])<3)&(state[:,5]>0)]
 n=min(30,90-t);z=int(np.flatnonzero(ids==p._last_best_idx)[0])
 i0=i1=z;H=F=np.zeros(len(ids))
 if n>0 and len(b) and costs.min()<0:
  assert np.linalg.norm(xy[z,0]-e[:2])<.05
  F,H=score(xy[:,1:n+1].astype(float),.1*np.arange(1,n+1),e,b)
  safe=costs<0;cap=max(.05,F[safe].min()+.02)
  cost=np.where(safe&(F<=cap),F+.04*costs,np.inf)
  # resolve ties in the author's original proposal order
  inv=np.argsort(ids)
  i0=inv[cost[inv].argmin()];i1=inv[(cost+H)[inv].argmin()]
 i=i1 if method=='joint' else i0
 idx=ids[i]
 p.last_best_vel[:]=p._vel_array[idx];p.last_best_off[:]=p._off_array[idx]
 p.apply_best_proposal()
 return action,i!=z,i1!=i0,[ids[z],ids[i0],ids[i1],F[i0],F[i1],H[i0],H[i1],p.last_best_vel[0],p.last_best_off[0]]
def attach(p):
 import textwrap,inspect,types
 import pufferlib.planning.pdm as m
 f=p._evaluate_proposals
 src=textwrap.dedent(inspect.getsource(f));key='sorted_idx = np.argsort(costs)'
 assert src.count(key)==1
 scope={}
 exec(src.replace(key,key+'\n        self.order4 = sorted_idx.copy()'),vars(m),scope)
 p._evaluate_proposals=types.MethodType(scope[f.__name__],p)
