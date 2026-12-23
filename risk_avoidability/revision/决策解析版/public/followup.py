"""Reexecute each recorded intervention to a common environment stop.
Never send a command to an actor after it has left the benchmark.
"""
import sys,json,gzip,random,ctypes,numpy as np,pandas as pd,os
from pathlib import Path
from fast5 import setup
setup()
import public17,reader,audit9,torch
from pufferlib.ocean.drive import binding
root=Path(__file__).parent

def execute(z):
 j=z['j'];bg=z['bg'];k=z['ego']
 seed=4872+j; random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);ctypes.CDLL(None).srand(seed)
 x=public17.newenv('ppo',bg);env=x._create_env(j,k)
 try:
    obs,_=env.reset()
    ids=env.get_state()[0]['active_agent_indices']
    idx=ids.index(k);n=env.num_agents;mask=np.arange(n)!=idx
    ac=x.config.action_config;other=x.other_planner_factory(env,ac,idx)
    prior=x.ego_planner_factory(env,ac,other,idx)
    if bg=='idm':binding.vec_set_idm_params(env.c_envs,1.,1.5,1.,3.)
    events={};near=[];end=None
    for t in range(90):
        final=np.zeros((n,2),np.float32)
        if end is None:
            final[idx]=z['log'][t]['cmd']
        final[mask]=other.plan(current_step=t,obs=obs[mask])
        obs,_,done,trunc,_=env.step(final)
        for _,i,l,g in audit9.edges(env.c_envs):
            if k in (i,l):continue
            key=f'{min(i,l)}-{max(i,l)}'
            if g==1:events.setdefault(key,t+1)
            else:near.append((t+1,key,g))
        ego=env.get_agent_log(idx)
        if end is None and (done[idx] or trunc[idx] or ego['goals_reached_this_episode']>0):
            end=t+1
            assert z['steps']==end and z['events']==events,(j,bg,end,z['steps'],events,z['events'])
            assert z['goal']==int(ego['completion_rate']>0)
            assert z['hit']==int(ego['collision_rate']>0)
            assert z['road']==int(ego['offroad_rate']>0)
        if trunc[idx] or done.all():break
    assert end is not None
    return dict(j=j,bg=bg,ego=k,end=end,horizon=t+1,events=events,near=near,goal=z['goal'],hit=z['hit'],road=z['road'])
 finally:env.close()

if __name__=='__main__':
 records=json.loads(gzip.decompress((root/'episodes.json.gz').read_bytes()))
 rows=[]
 for name,a in records.items():
    if '_fixed_' not in name or not a:continue
    memo={}
    for m,z in a.items():
        if 'identical'in z:continue
        memo[m]=execute(z)
    for m,z in a.items():
        r=memo[z.get('identical',m)]
        rows.append(dict(method=m,**r))
    print(name,flush=True)
 (root/'continued_all.json.gz').write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
