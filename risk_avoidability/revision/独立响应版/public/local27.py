"""Causal scope / peak increment intervention on BehaviorBench.
Every variant uses the same 18 proposals and the same two ego filters.
No simulation outcomes or label trajectories enter proposal scoring.
"""
import inspect, types
import rated17 as template
from rated17 import *
policies=['matched','without','direct','ego','nested','bypass']

def select27(self,reward,valid):
 if self._proposal_other_is_idm:
    self.first=self.track;self.track={}
    self.live1=self.live;self.live=[]
    self.q1=decode14.score(self.fore,self.poses);self.poses=[]
    return int(np.argmax(reward))
 n=len(reward)
 assert n==18
 z=int(np.argmax(reward[:15]))
 if valid.any():self.both+=1
 def original(flag):
    self.ledger.append({key:[z,z,z,0.,0.,flag,z,0,0,0,0.,0.,0.,0,0,self._current_step] for key in policies})
    return z
 if not valid[z]:return original(0)
 pairs=sorted(set(self.first)|set(self.track))
 keys=[a for a in pairs if self.k in a[:2]] or [None]
 ne=len(keys);keys+=([a for a in pairs if self.k not in a[:2]] or [None])
 e=np.stack([np.stack([a.get(key,np.zeros(n)) for key in keys],axis=1) for a in (self.first,self.track)])
 F=e[:,:,:ne].max(-1)
 S=np.stack([np.broadcast_to(v,(n,)) for v in (self.q1,decode14.score(self.fore,self.poses))])
 f=(.7*F+.3*S).mean(0)
 # Base planner and ego-only reference use only the first 15.
 # New proposals cannot change either reference through this selection.
 mild=(self._off_array==self._off_array[z])&(abs(self._vel_array-self._vel_array[z])<=5.57)
 cost=.04*(reward[z]-reward)
 eligible=valid&(reward>=reward[z]-.7)
 ev=e[:,:,:ne]>=1.
 eligible &= ~(ev&~ev[:,z:z+1,:]).any((0,2)) & (f<=f[z])
 assert eligible[z]
 if eligible.sum()==1:return original(int(f[z]>.05))
 old=np.arange(n)<15
 w=np.ones((1,2))*.5
 _,r,_,_=rank(f[None],(eligible&old)[None],mild[None],cost[None],np.array([z]),e[None],e[None,:,z:z+1,:],w,'solo',ne)
 a=int(r[0])
 ok=eligible&~(ev&~ev[:,a:a+1,:]).any((0,2))&(f<=f[a])
 if f[a]>.05:ok&=np.arange(n)==a
 assert ok[a] and f[a]<=f[z]
 speed=np.linalg.norm(self.hist[-1][self.k,2:4])
 anchors=valid&(self._off_array==0)
 h=int(np.where(anchors,abs(self._vel_array-speed),np.inf).argmin()) if anchors.any() else z
 bg=e[:,:,ne:]
 frames=np.array([(-1 if q is None else q[2]) for q in keys[ne:]])
 live=np.stack([self.live1,self.live]) # response, time, action
 # Compare at the very same physical instants. A rollout already
 # terminated for the ego cannot be used as a zero-risk reference.
 common=live[:,:,ok].all(2)&live[:,:,h]
 observed=common[:,frames]
 varying=(np.ptp(bg[:,ok],axis=1)>1e-8)&observed
 varying15=(np.ptp(bg[:,ok&old],axis=1)>1e-8)&observed
 def risk(mask):
    local=bg*mask[:,None,:]
    anchor=local[:,h:h+1,:]
    # Identical axes for all three maxima. No expectation/tail mismatch.
    N=np.minimum(local,anchor).max((0,2))
    P=np.maximum(0,local-anchor).max((0,2))
    D=local.max((0,2))
    assert (D<=N+P+1e-12).all()
    return N,P,D
 N,P,D=risk(varying);N15,P15,_=risk(varying15)
 active=int(varying.any());alarm=int(f[z]>.05 or active)
 count=int(ok.sum());gain=float(P[a]-P[ok].min())
 b=c=d=u=a
 if active:
    b=int(np.where(ok,f+cost+N+P,np.inf).argmin())
    c=int(np.where(ok,f+cost+N,np.inf).argmin())
    d=int(np.where(ok,f+cost+D,np.inf).argmin())
 if varying15.any():u=int(np.where(ok&old,f+cost+N15+P15,np.inf).argmin())
 assert all(ok[v] and f[v]<=f[a] for v in (b,c,d,u))
 result={m:[z,a,k,float(P[k]),float(f[z]-f[k]),alarm,h,count,active,gain,float(D[k]),float(N[k]),float(cost[k]),int(varying15.any()),int((N+P-D)[ok].max()>1e-8),self._current_step] for m,k in zip(policies,[b,c,d,a,u,z])}
 self.ledger.append(result)
 return result[self.variant][2]

def extend(p):
 """Original speed grid plus a speed-matched -0.5/0/+0.5 m triplet."""
 import pufferlib.planning.pdm as m
 assert len(p._vel_array)==15
 p.batch_env.close()
 p._vel_array=np.r_[p._vel_array,np.zeros(3,dtype='f')]
 p._off_array=np.r_[p._off_array,np.array([-.5,0,.5],dtype='f')]
 p._num_proposals=18
 with separate(480):
  p.batch_env=m.DriveBatch.from_env(p.env,18,ego_agent_idx=p.agent_idx)
  c=p.config
  m.binding.vec_set_idm_params(p.batch_env.c_envs,c.idm_min_gap,c.idm_headway_time,c.idm_accel_max,c.idm_decel_max)
# Keep the upstream Hybrid/PDM and the frozen network exactly as in the previous adapter.
code=inspect.getsource(template.rollout)
code=code[:code.index(' def choose(')]+' choose=select27\n'+code[code.index(' p.observe='):]
assert code.count('key=(min(i,l),max(i,l))')==1
code=code.replace('key=(min(i,l),max(i,l))','key=(min(i,l),max(i,l),(-1 if self.k in (i,l) else t))')
code=code.replace('if t%2==1','self.live.append(~previous)\n  if t%2==1')
code=code.replace('self.track={};self.poses=[]','self.track={};self.poses=[];self.live=[]\n  self._vel_array[-3:]=np.clip(np.linalg.norm(self.hist[-1][self.k,2:4]),.5,100/3.6)')
# PDM normalizes dynamic goal/lane/jerk components over the proposal set.
# Use the unmodified first 15 bounds for ALL policies, so that extra probes
# cannot implicitly reorder the original alternatives or change switching.
def fixed_scale(body):
    for var in ['final_goal_dists','total_lane_distance','total_jerk_rewards']:
        for op in ('min','max'):
            origin=var+'.'+op+'()'
            assert body.count(origin)==1
            body=body.replace(origin,var+'[:15].'+op+'()')
    body=body.replace('int(viable_mask.sum())','int(viable_mask[:15].sum())')
    body=body.replace('float(reward.max())','float(reward[:15].max())')
    assert body.count('reward = goal_dist_score + lane_dist_score + speed_score + jerk_score')==1
    body=body.replace('reward = goal_dist_score + lane_dist_score + speed_score + jerk_score','reward = np.clip(goal_dist_score,0.,2.) + np.clip(lane_dist_score,0.,1.) + speed_score + np.clip(jerk_score,0.,1.)')
    return body
code=code.replace('scope={};exec(code,vars(m),scope)','scope={};exec(fixed_scale(code),vars(m),scope)')
exec(code,globals())
trialcode=inspect.getsource(template.trial)
trialcode=trialcode.replace('rollout(p.pdm,k,method)','extend(p.pdm);rollout(p.pdm,k,method)')
trialcode=trialcode.replace("out['close']=close","out['close']=close;out['decisions']=[[i,d] for i,d in enumerate(commands) if len({row[2] for row in d.values()})>1];out['stats']=[sum(int(test(x['ego'])) for x in commands) for test in [lambda x:x[7]>1,lambda x:x[8],lambda x:x[9]>1e-8,lambda x:x[13],lambda x:x[14]]]")
exec(trialcode,globals())
