import os
"""Matched BehaviorBench evaluation. Same PPO and Hybrid policies; only their candidate rank is varied."""
from bench4 import *
import numpy as np, audit9 as pairs5, reader, random, ctypes, traceback
def newenv(method,bg):
 c=load_eval_config([])
 m=method if method in ['pdm','ppo','hybrid','conditioned_normal','conditioned_caut'] else 'hybrid'
 for key,t in [('planner',m),('traffic',bg)]:
  c[key]['type']=t
  if t.startswith('conditioned'):c[key][t].update(weights_path='bb/weights/conditioned_ppo.pt',device='cpu')
  elif t=='ppo':c[key][t].update(weights_path='bb/weights/simple_ppo.pt',device='cpu')
  elif t=='hybrid':c[key][t].update(ppo_weights_path='bb/weights/simple_ppo.pt',device='cpu')
 ec=EvaluatorConfig(output_dir='/tmp',split='validation',action_type='continuous',episode_length=91,goal_behavior=3,termination_mode=1,collision_behavior=2,offroad_behavior=2,viz=False,planner_viz=False)
 if m.startswith("conditioned"):
  ec.reward_conditioning=True;ec.creward_deterministic=True;ec.creward_ego=c["planner"][m]["creward"];ec.creward_traffic=[ec.creward_ego]
 return Evaluator(ec,partial(create_ego_planner,c),partial(create_traffic_controller,c))
import audit14,decode14,contextlib
@contextlib.contextmanager
def separate(seed):
 lib=ctypes.CDLL(None)
 lib.initstate.restype=ctypes.c_void_p;lib.setstate.argtypes=[ctypes.c_void_p]
 block=ctypes.create_string_buffer(128)
 state=lib.initstate(int(seed),block,128)
 assert state
 py=random.getstate();npstate=np.random.get_state()
 try:
  with torch.random.fork_rng(devices=[]):
   yield
 finally:
  lib.setstate(state);random.setstate(py);np.random.set_state(npstate)

from choice14r import select
from choice15c import positive,choose15
from safe17 import rank
policies=['paired','remove','average','ego','bypass']
def rollout(p,k,method):
 import inspect,types,textwrap
 import pufferlib.planning.pdm as m
 with separate(498):
  decode14.net()
  p.second=m.DriveBatch.from_env(p.env,p._num_proposals,ego_agent_idx=p.agent_idx)
  c=p.config
  m.binding.vec_set_idm_params(p.second.c_envs,c.idm_min_gap,c.idm_headway_time,c.idm_accel_max,c.idm_decel_max)
 p._proposal_other_planner=None
 p.ledger=[];p.k=k;p.variant=method;p.hist=[];p.Q=0;p.both=0
 def observe(self,t,previous):
  if t%2==1 and t<30:
   loc=audit14.pose(self.batch_env.c_envs,self.k)
   loc[previous,3]=1
   self.poses.append(loc)
  for j,i,l,g in audit14.edges(self.batch_env.c_envs):
   if previous[j] or g< -2.5:continue
   key=(min(i,l),max(i,l))
   if key not in self.track:self.track[key]=np.zeros(self._num_proposals)
   a=self.track[key];a[j]=max(a[j],1. if g>0 else .5*(1+(1+g)/1.5))
 def choose(self,reward,valid):
  if self._proposal_other_is_idm:
   self.first=self.track;self.track={}
   self.q1=decode14.score(self.fore,self.poses);self.poses=[]
   return int(np.argmax(reward))
  n=len(reward);z=int(np.where(valid,reward,-np.inf).argmax()) if valid.any() else int(np.argmax(reward))
  if not valid.any():
   self.ledger.append({key:[z,z,z,0.,0.,0] for key in policies})
   return z
  self.both+=1
  pairs=sorted(set(self.first)|set(self.track))
  keys=[a for a in pairs if self.k in a] or [None]
  ne=len(keys); keys+=([a for a in pairs if self.k not in a] or [None])
  e=np.stack([np.stack([a.get(key,np.zeros(n)) for key in keys],axis=1) for a in (self.first,self.track)])
  F=e[:,:,:ne].max(-1)
  S=np.stack([np.broadcast_to(v,(n,)) for v in (self.q1,decode14.score(self.fore,self.poses))])
  mild=(self._off_array==self._off_array[z]) & (abs(self._vel_array-self._vel_array[z])<=5.57)
  cost=.04*(reward[z]-reward)
  eligible=valid&(reward>=reward[z]-.7)
  original=int(np.argmax(reward))
  # Reject any new predicted ego contact vs the original generator, as well as vs the ego reference.
  f=(.7*F+.3*S).mean(0)
  selfevent=e[:,:,:ne]>=1.
  dominated=(selfevent&~selfevent[:,z:z+1,:]).any((0,2))
  eligible &= ~dominated & (f<=f[z])
  assert eligible[z]
  # Gate on actionable conflict. Ignore background pairs which are unaffected by every eligible proposal.
  active=np.ptp(e[:,eligible,ne:],axis=1)>1e-10
  alarm=int(f[z]>.05 or np.any((e[:,z,ne:]>0)&active))
  result={}
  if not alarm or eligible.sum()==1:
   self.ledger.append({key:[original,original,original,0.,0.,alarm] for key in policies})
   return original
  for key,mode in [('paired','res'),('remove','resplain'),('average','plain')]:
   k,r,B,X=rank(f[None],eligible[None],mild[None],cost[None],np.array([z]),e[None],e[None,:,z:z+1,:],np.ones((1,2))*.5,mode,ne)
   a,b=int(r[0]),int(k[0])
   assert f[b]<=f[a]<=f[z]
   result[key]=[original,a,b,float(X[0,b]),float(f[z]-f[b]),alarm]
  result['bypass']=[original,a,original,0.,0.,alarm]
  result['ego']=[original,a,a,0.,float(f[z]-f[a]),alarm]
  self.ledger.append(result)
  return result[self.variant][2]
 p.observe=types.MethodType(observe,p);p.choose=types.MethodType(choose,p)
 code=textwrap.dedent(inspect.getsource(p._evaluate_proposals))
 assert code.count('previously_done = done_mask.copy()')==1 and code.count('self.last_num_viable_proposals = int(viable_mask.sum())')==1
 code=code.replace('previously_done = done_mask.copy()','previously_done = done_mask.copy()\n        self.observe(t,previously_done)')
 code=code.replace('self.last_num_viable_proposals = int(viable_mask.sum())','self.last_num_viable_proposals = int(viable_mask.sum())\n    best_idx=self.choose(reward,viable_mask)\n    self._last_best_idx=best_idx')
 scope={};exec(code,vars(m),scope);evaluate=scope['_evaluate_proposals']
 def paired(self,snapshot_handle,extract_trajectories=False,apply_result=True):
  self.fore=decode14.forecast(self.hist,k,self.road)
  self.Q+=int(self.fore is not None)
  self.track={};self.poses=[]
  self._proposal_other_is_idm=True
  original=self.batch_env
  with separate(498+self._current_step):
   self.batch_env=self.second
   try:evaluate(self,snapshot_handle,False,False)
   finally:self.batch_env=original
  self._proposal_other_is_idm=False
  evaluate(self,snapshot_handle,extract_trajectories,apply_result)
 p._evaluate_proposals=types.MethodType(paired,p)

def trial(j,method,bg):
 seed=4872+j
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);ctypes.CDLL(None).srand(seed)
 x=newenv(method,bg);a=json.load(gzip.open(f'raw/{j:03d}.json.gz'));k=a['metadata']['sdc_track_index']
 out=dict(j=j,scenario=a['scenario_id'],method=method,bg=bg,ego=k)
 env=x._create_env(j,k);p=None
 if env is None:return out
 try:
  obs,_=env.reset();ids=env.get_state()[0]['active_agent_indices']
  if k not in ids:return out
  idx=ids.index(k);n=env.num_agents
  state=np.asarray(reader.read(env.c_envs))
  assert state[k,8]==a['objects'][k]['id']
  ac=x.config.action_config;other=x.other_planner_factory(env,ac,idx) if n>1 else None
  p=x.ego_planner_factory(env,ac,other,idx)
  rollout(p.pdm,k,method)
  off=audit14.pose(env.c_envs,k)[0,4:]
  xy=a['objects'][k]['position'][0]
  assert np.linalg.norm(state[k,:2]+off-[xy['x'],xy['y']])<.1
  p.pdm.road=decode14.surface(a,off)
  commands=[]
  mask=np.arange(n)!=idx;ev={};used=0;delta=0;num=0
  close=[];trace=[];decisions=[]
  for t in range(91):
   if os.getenv('TRACE17'):trace.append(np.array(reader.read(env.c_envs)))

   before=np.array(reader.read(env.c_envs),copy=True)
   p.pdm.hist=(p.pdm.hist+[before])[-9:]
   final=np.zeros((n,2),dtype='f')
   final[idx]=p.plan(current_step=t,obs=obs[idx],extract_trajectories=False)
   if getattr(p,'_using_pdm',False):
    used+=1
    commands.append(p.pdm.ledger[-1])
    z,i,l,*_=commands[-1][method];num+=int(z!=l);delta+=int(i!=l)
   np.testing.assert_array_equal(before,reader.read(env.c_envs))
   if os.getenv('TRACE17'):decisions.append(commands[-1] if p._using_pdm else {})
   if other:final[mask]=other.plan(current_step=t,obs=obs[mask])
   obs,r,d,tr,ii=env.step(final)
   for _,i,l,g in audit14.edges(env.c_envs):
    if g>=-2.5:close.append([t+1,int(min(i,l)),int(max(i,l)),float(max(0,-1-g))])
   for _,i,l,g in pairs5.edges(env.c_envs):
    if g==1 and i!=k and l!=k:ev.setdefault(f'{min(i,l)}-{max(i,l)}',t+1)
   z=env.get_agent_log(idx)
   if d[idx] or tr[idx] or z['goals_reached_this_episode']>0:break
  out.update(checks=t+1,n=n,steps=t+1,v0=float(np.linalg.norm(state[k,2:4])),hit=int(z['collision_rate']>0),road=int(z['offroad_rate']>0),goal=int(z['completion_rate']>0),comp=1-min(1,z['comfort_violations']/(3*max(1,z['lane_distance_count']))),events=ev,used=used,changed=num,delta=delta)
  if os.getenv('TRACE17'):
    trace.append(np.array(reader.read(env.c_envs)))
    np.savez_compressed(Path(os.getenv('TRACE17'))/f'{j}_{bg}_{method}.npz',trace=np.stack(trace),off=off,ego=k,commands=json.dumps(decisions))
  out['close']=close
  out.update(alarms=sum(c[method][5] for c in commands),Q=p.pdm.Q,both=p.pdm.both,reuse={m:dict(delta=sum(c[m][1]!=c[m][2] for c in commands),changed=sum(c[m][0]!=c[m][2] for c in commands)) for m in policies if all(c[m][2]==c[method][2] for c in commands)})
  return out
 finally:
  if hasattr(p,'pdm') and hasattr(p.pdm,'second'):p.pdm.second.close()
  if hasattr(p,'batch_env'):p.batch_env.close()
  if hasattr(p,'pdm') and hasattr(p.pdm,'batch_env'):p.pdm.batch_env.close()
  env.close()
if __name__=='__main__':
 from fast5 import setup;setup()
 start,end,step=map(int,sys.argv[1:4]);bg=sys.argv[4]
 for j in range(start,end,step):
  for method in sys.argv[5:]:
   f=Path(f'log/{j}_{method}_{bg}.json')
   if not f.exists():
    r=trial(j,method,bg);print(r,flush=True);f.write_text(json.dumps(r))
