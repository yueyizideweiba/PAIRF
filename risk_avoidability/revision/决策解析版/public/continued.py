"""Post-event diagnostic. Only the first few ego requests differ from author PPO."""
import sys,os,json,gzip,random,ctypes,numpy as np,pandas as pd
from pathlib import Path
from fast5 import setup
if 'execute32' not in sys.modules:setup()
import public17,reader,audit9,audit14,torch
from pufferlib.ocean.drive import binding
root=Path(__file__).parent

def run(j,kick,cap,turn,duration,pair,trace=None):
 seed=4872+j
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);ctypes.CDLL(None).srand(seed)
 src=json.load(gzip.open(f'raw/{j}.json.gz'))
 k=src['metadata']['sdc_track_index']
 x=public17.newenv('ppo','idm');env=x._create_env(j,k)
 try:
    obs,_=env.reset()
    ids=env.get_state()[0]['active_agent_indices']
    idx=ids.index(k);n=env.num_agents;mask=np.arange(n)!=idx
    ac=x.config.action_config;other=x.other_planner_factory(env,ac,idx)
    prior=x.ego_planner_factory(env,ac,other,idx)
    binding.vec_set_idm_params(env.c_envs,1.,1.5,1.,3.)
    events={};near=[];record=[];action_count=0;min_ego=8.
    for t in range(90):
        state=np.asarray(reader.read(env.c_envs))
        cmd=prior.plan(current_step=t,obs=obs[idx])
        new=cmd.copy()
        if kick<=t<kick+duration:
            speed=np.linalg.norm(state[k,2:4])
            if cap<4:new[0]=.5 if cap==2 else max(-speed/.4,min(cmd[0],cap/4))
            new[1]=np.clip(cmd[1]+turn,-1,1)
            action_count+=not np.array_equal(cmd,new)
        if trace is not None and (t==0 or ended is None):trace.append(new.copy())
        final=np.zeros((n,2),np.float32)
        final[idx]=new;final[mask]=other.plan(current_step=t,obs=obs[mask])
        obs,_,done,trunc,_=env.step(final)
        for _,i,l,g in audit9.edges(env.c_envs):
            key=f'{min(i,l)}-{max(i,l)}'
            if g==1:events.setdefault(key,t+1)
        for _,i,l,g in audit14.edges(env.c_envs):
            key=f'{min(i,l)}-{max(i,l)}'
            if k in (i,l):min_ego=min(min_ego,max(0.,-1.-g))
            if key==pair:near.append((t+1,max(0.,-1.-g)))
        z=env.get_agent_log(idx)
        if t==0:ended=None
        if ended is None and (done[idx] or trunc[idx] or z['goals_reached_this_episode']>0):
            ended=t+1;ego_log=z.copy()
        if trunc[idx] or done.all():break
    if ended is not None:z=ego_log
    return dict(j=j,kick=kick,cap=cap,turn=turn,duration=duration,action_count=action_count,ego=k,steps=ended,observed=t+1,hit=int(z['collision_rate']>0),road=int(z['offroad_rate']>0),goal=int(z['completion_rate']>0),events=json.dumps(events),pair=pair,target=events.get(pair,0),min_ego=min_ego,clearance=min([x[1] for x in near]+[8.]))
 finally:env.close()

if __name__=='__main__':
 cases=[(0,4.,0.,0),(0,-2.,0.,4),(12,-4.,-.12,8)]
 for k in range(12,24):
    for d in (1,2,4):cases.append((k,2.,0.,d))
 q=pd.DataFrame([run(14001,*row,'9-11') for row in cases])
 q.to_csv(root/'continued.csv',index=False)
 print(q.to_string(index=False))
