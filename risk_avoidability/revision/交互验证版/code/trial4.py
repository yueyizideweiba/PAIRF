from bench4 import *
import reader,random,traceback,gc,ctypes
from pufferlib.ocean.drive import binding
def trial(j,method,bg='idm',save=False):
 seed=4872+j
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);ctypes.CDLL(None).srand(seed)
 x=make('pdm' if method in ('joint','field') else method,bg)
 a=json.load(gzip.open(f'raw/{j:03d}.json.gz'));k=a['metadata']['sdc_track_index'];s=a['scenario_id']
 env=x._create_env(j,k);p=None
 if env is None:return dict(skip=True,j=j)
 try:
  obs,_=env.reset()
  ss=env.get_state()[0];ids=ss['active_agent_indices']
  if k not in ids:return dict(skip=True,j=j,scenario=s)
  idx=ids.index(k);n=env.num_agents
  assert n==len(ids) and k<len(a['objects'])
  first=np.asarray(reader.read(env.c_envs))
  assert first[k,8]==a['objects'][k]['id'] and np.allclose(first[k,:2],[ss['entities'][k][l] for l in ['x','y']])
  del ss
  ac=x.config.action_config
  other=x.other_planner_factory(env,ac,idx) if n>1 else None
  p=x.ego_planner_factory(env,ac,other,idx)
  if method in ("joint","field"):
   from policy4 import attach
   attach(p)
  info=[];trace=[];count=0;npair=0;speed=0;dt=0;rewards=0
  mask=np.arange(n)!=idx
  for t in range(91):
   final=np.zeros((n,2),dtype='f')
   state=np.asarray(reader.read(env.c_envs))
   if save:trace.append(state)
   speed+=np.linalg.norm(state[k,2:4])
   start=time.perf_counter()
   if method in ('joint','field'):
    from policy4 import decide
    final[idx],nc,nr,vec=decide(p,state,k,t,obs[idx],method)
    count+=int(nc);npair+=int(nr)
    if save:info.append(vec)
   else:final[idx]=p.plan(current_step=t,obs=obs[idx],extract_trajectories=False)
   dt+=time.perf_counter()-start
   if other:final[mask]=other.plan(current_step=t,obs=obs[mask])
   obs,r,d,tr,ii=env.step(final);rewards+=r[idx]
   z=env.get_agent_log(idx)
   if d[idx] or tr[idx] or z['goals_reached_this_episode']>0:break
  if save:
   np.savez_compressed(f'log/{j}_{method}_{bg}.npz',a=trace,k=k,info=info)
  return dict(j=j,scenario=s,method=method,bg=bg,ego=k,n=n,v0=float(np.linalg.norm(first[k,2:4])),steps=t+1,hit=int(z['collision_rate']>0),out=int(z['offroad_rate']>0),goal=int(z['completion_rate']>0),v=speed/(t+1),reward=rewards,comfort=1-min(1,z['comfort_violations']/(3*max(1,z['lane_distance_count']))),changed=count,pair=npair,ms=dt*1000/(1+t))
 finally:
  if hasattr(p,'batch_env'):p.batch_env.close()
  if hasattr(p,'pdm') and hasattr(p.pdm,'batch_env'):p.pdm.batch_env.close()
  env.close()
def main(args):
 start,end,step=map(int,args[:3]);bg=args[3]
 for j in range(start,end,step):
  for method in args[4:]:
   dest=Path(f'log/{j}_{method}_{bg}.json')
   if dest.exists() and not os.getenv('SAVE_EP'):continue
   try:
    d=trial(j,method,bg,bool(os.getenv('SAVE_EP')))
    print(d,flush=True);dest.write_text(json.dumps(d,default=float))
   except Exception:traceback.print_exc()
  if j%5==0:gc.collect()
if __name__=='__main__':main(sys.argv[1:])
