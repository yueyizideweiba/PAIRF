"""Actuator diagnostic using PPO, not a replacement ranking or a second benchmark."""
import numpy as np, os, gzip, json, pandas as pd, random, ctypes, torch
from pathlib import Path
from fast5 import setup
setup()
import public17,audit9,reader
from pufferlib.ocean.drive import binding
root=Path(__file__).resolve().parent

def simulate(j,bg,limit):
 seed=4872+j
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);ctypes.CDLL(None).srand(seed)
 src=json.load(gzip.open(f'raw/{j}.json.gz'))
 k=src['metadata']['sdc_track_index']
 x=public17.newenv('ppo',bg);env=x._create_env(j,k)
 try:
    obs,_=env.reset()
    ids=env.get_state()[0]['active_agent_indices']
    idx=ids.index(k);n=env.num_agents;mask=np.arange(n)!=idx
    ac=x.config.action_config;other=x.other_planner_factory(env,ac,idx) if n>1 else None
    prior=x.ego_planner_factory(env,ac,other,idx)
    if bg=='idm':binding.vec_set_idm_params(env.c_envs,1.,1.5,1.,3.)
    previous=0.;commands=[];events={};ego_end=None
    for t in range(90):
        final=np.zeros((n,2),np.float32)
        if ego_end is None:
            state=reader.read(env.c_envs)[k]
            raw=prior.plan(current_step=t,obs=obs[idx]).copy()
            v=np.hypot(state[2],state[3])
            lim=min(.55,np.arctan(4.*state[5]/max(1.,v**2)))
            cmd=raw.copy()
            if limit:
                target=np.clip(raw[1],-lim,lim)
                cmd[1]=np.clip(target,previous-.06,previous+.06)
            final[idx]=cmd
            commands.append([float(v),float(raw[1]),float(cmd[1]),float(cmd[0]),float(cmd[1]-previous),float(lim)])
            previous=float(cmd[1])
        if other:final[mask]=other.plan(current_step=t,obs=obs[mask])
        obs,_,done,trunc,_=env.step(final)
        for _,i,l,g in audit9.edges(env.c_envs):
            if k in (i,l):continue
            if g==1:events.setdefault(f'{min(i,l)}-{max(i,l)}',t+1)
        z=env.get_agent_log(idx)
        if ego_end is None and (done[idx] or trunc[idx] or z['goals_reached_this_episode']>0):
            ego_end=t+1;stat=dict(hit=int(z['collision_rate']>0),road=int(z['offroad_rate']>0),goal=int(z['completion_rate']>0),npairs=len(events))
        if trunc[idx] or done.all():break
    c=np.asarray(commands)
    return dict(j=j,bg=bg,limit=int(limit),steps=ego_end,**stat,continued=len(events),steer_jump=int(np.sum(abs(c[:,4])>.060001)),lat_excess=int(np.sum(abs(c[:,2])>c[:,5]+1e-6)),changes=int(np.sum(c[:,1]!=c[:,2])),events=events,commands=commands)
 finally:env.close()

if __name__=='__main__':
 outcomes=[]
 for j in pd.read_csv(root/'selected.csv').j:
  for bg in ['idm','ppo']:
   for limited in [False,True]:
    a=simulate(j,bg,limited)
    if not limited:
     ref=json.loads(Path('results',f'{j}_locked_{bg}.json').read_text())['ppo']
     assert all(a[q]==ref[q] for q in ['hit','road','goal','steps'])
    outcomes.append(a)
  print(j,flush=True)
 out=Path(os.environ.get('RESULTS_OUT',str(root)))
 (out/'actuator.json.gz').write_bytes(gzip.compress(json.dumps(outcomes,sort_keys=True,separators=(',',':')).encode(),mtime=0))
