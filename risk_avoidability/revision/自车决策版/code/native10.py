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
def rollout(p,k,method):
 import inspect,types,textwrap
 import pufferlib.planning.pdm as m
 p._proposal_other_is_idm=True
 p._proposal_other_planner=None
 p.ledger=[];p.track={};p.k=k;p.variant=method
 if method=='response':return
 def observe(self,t,previous):
  if t%2!=1:return
  for j,i,l,g in pairs5.edges(self.batch_env.c_envs):
   if previous[j]:continue
   key=(min(i,l),max(i,l))
   if key not in self.track:self.track[key]=np.zeros(self._num_proposals)
   a=self.track[key];a[j]=max(a[j],g)
 def select(self,reward,valid):
  from choice10 import select as decide
  ref=int(np.argmax(reward))
  n=len(reward)
  F=np.zeros(n);g=[np.zeros(n)]
  for pair,values in self.track.items():
   if self.k in pair:F=np.maximum(F,values)
   else:g.append(values)
  self.track.clear()
  if not valid.any():
   self.ledger.append([ref,ref,ref,0,0])
   return ref
  z=int(np.where(valid,reward,-np.inf).argmax())
  eligible=valid & (reward>=reward[z]-.7)
  mild=(self._off_array==self._off_array[z]) & (abs(self._vel_array-self._vel_array[z])<=5.57)
  J=.04*(reward[z]-reward)
  k,r,B,X,Y=decide(F[None],eligible[None],mild[None],J[None],np.array([z]),np.stack(g,axis=1)[None,None],np.ones((1,1)),self.variant)
  a,b=int(r[0]),int(k[0])
  self.ledger.append([z,a,b,float(X[0,b]),float(Y[0,b])])
  return b
 p.observe=types.MethodType(observe,p);p.choose=types.MethodType(select,p)
 code=textwrap.dedent(inspect.getsource(p._evaluate_proposals))
 assert code.count('previously_done = done_mask.copy()')==1 and code.count('self.last_num_viable_proposals = int(viable_mask.sum())')==1
 code=code.replace('previously_done = done_mask.copy()','previously_done = done_mask.copy()\n        self.observe(t,previously_done)')
 code=code.replace('self.last_num_viable_proposals = int(viable_mask.sum())','self.last_num_viable_proposals = int(viable_mask.sum())\n    best_idx=self.choose(reward,viable_mask)\n    self._last_best_idx=best_idx')
 scope={};exec(code,vars(m),scope);p._evaluate_proposals=types.MethodType(scope['_evaluate_proposals'],p)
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
  mask=np.arange(n)!=idx;ev={};used=0;delta=0;num=0
  for t in range(91):
   before=np.array(reader.read(env.c_envs),copy=True)
   final=np.zeros((n,2),dtype='f')
   final[idx]=p.plan(current_step=t,obs=obs[idx],extract_trajectories=False)
   if getattr(p,'_using_pdm',False):
    used+=1
    z,i,l,*_=p.pdm.ledger[-1];num+=int(z!=l);delta+=int(i!=l)
   np.testing.assert_array_equal(before,reader.read(env.c_envs))
   if other:final[mask]=other.plan(current_step=t,obs=obs[mask])
   obs,r,d,tr,ii=env.step(final)
   for _,i,l,g in pairs5.edges(env.c_envs):
    if g==1 and i!=k and l!=k:ev.setdefault(f'{min(i,l)}-{max(i,l)}',t+1)
   z=env.get_agent_log(idx)
   if d[idx] or tr[idx] or z['goals_reached_this_episode']>0:break
  out.update(checks=t+1,n=n,steps=t+1,v0=float(np.linalg.norm(state[k,2:4])),hit=int(z['collision_rate']>0),road=int(z['offroad_rate']>0),goal=int(z['completion_rate']>0),comp=1-min(1,z['comfort_violations']/(3*max(1,z['lane_distance_count']))),events=ev,used=used,changed=num,delta=delta)
  return out
 finally:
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
