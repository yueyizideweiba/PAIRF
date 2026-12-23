"""Execute and log every branch; never merge branches after their commands differ."""
import sys,os,numpy as np, json,gzip,random,ctypes,time,fcntl
import pandas as pd
from pathlib import Path
from fast5 import setup
setup()
import public17, audit9, reader, audit14, torch
from pair38 import Control,POLICIES,decode14
from pufferlib.ocean.drive import binding

def trial(j,bg,method):
 seed=4872+j
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);ctypes.CDLL(None).srand(seed)
 src=json.load(gzip.open(f'raw/{j}.json.gz'))
 k=src['metadata']['sdc_track_index']
 x=public17.newenv('ppo',bg);env=x._create_env(j,k)
 if env is None:return None
 ctl=None
 try:
    obs,_=env.reset()
    ids=env.get_state()[0]['active_agent_indices']
    if k not in ids:return None
    idx=ids.index(k);n=env.num_agents;mask=np.arange(n)!=idx
    ac=x.config.action_config;other=x.other_planner_factory(env,ac,idx) if n>1 else None
    prior=x.ego_planner_factory(env,ac,other,idx)
    if bg=='idm':binding.vec_set_idm_params(env.c_envs,1.,1.5,1.,3.)
    off=audit14.pose(env.c_envs,k)[0,4:]
    ctl=Control(env,idx,k,prior,decode14.surface(src,off))
    trace=[];events={};near=[];record=[];same=set(POLICIES)
    speeds=[];accelerations=[];gaps=[];speeds_near={};actual=[]
    all_events={};all_near=[]
    for t in range(90):
        state=np.asarray(reader.read(env.c_envs))
        if not t:
            assert state[k,8]==src['objects'][k]['id']
            assert np.linalg.norm(state[k,:2]+off-[src['objects'][k]['position'][0][a] for a in ('x','y')])<.1
        speeds.append(float(np.linalg.norm(state[k,2:4])))
        actual.append([[i,round(float(state[i,0]),4),round(float(state[i,1]),4),round(float(state[i,2]),4),round(float(state[i,3]),4)] for i in ids if state[i,0]>-9000])
        cmds,log=ctl.plan(t,obs[idx],state)
        np.testing.assert_array_equal(state,reader.read(env.c_envs))
        cmd=cmds[method]
        same={m for m in same if np.array_equal(cmds[m],cmd)}
        log.update(t=t,cmd=cmd.tolist(),other={m:v.tolist() for m,v in cmds.items() if not np.array_equal(cmd,v)})
        record.append(log)
        final=np.zeros((n,2),np.float32)
        final[idx]=cmd
        if other:final[mask]=other.plan(current_step=t,obs=obs[mask])
        obs,_,done,trunc,_=env.step(final)
        for _,i,l,g in audit9.edges(env.c_envs):
            if k in (i,l): continue
            key=f'{min(i,l)}-{max(i,l)}'
            if g==1:events.setdefault(key,t+1)
            else:near.append([t+1,key,round(g,5)])
        gaps.append(min([max(0.,-1.-g) for _,i,l,g in audit14.edges(env.c_envs) if k in (i,l)]+[8.]))
        z=env.get_agent_log(idx)
        if done[idx] or trunc[idx] or z['goals_reached_this_episode']>0:break
    return dict(j=j,bg=bg,scenario=src['scenario_id'],ego=k,n=n,method=method,steps=t+1,hit=int(z['collision_rate']>0),road=int(z['offroad_rate']>0),goal=int(z['completion_rate']>0),comp=1-min(1,z['comfort_violations']/(3*max(1,z['lane_distance_count']))),events=events,near=near,gaps=gaps,speeds=speeds,actual=actual,log=record,same=sorted(same))
 finally:
    if ctl:ctl.close()
    env.close()

if __name__=='__main__':
 root=Path(__file__).parent
 for j in pd.read_csv(root/os.getenv('LIST','selected.csv')).j:
  for bg in sys.argv[1:]:
   f=Path('results')/f'{j}_matched_{bg}.json'
   if f.exists():continue
   with f.with_suffix('.lock').open('w') as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    if f.exists():continue
    now=time.monotonic()
    runs={}
    for m in POLICIES:
        if m in runs:continue
        d=trial(j,bg,m)
        if d is None:break
        runs[m]=d
        for h in d['same']:runs.setdefault(h,dict(identical=m))
    f.with_suffix('.tmp').write_text(json.dumps(runs))
    f.with_suffix('.tmp').replace(f)
    print(j,bg,[m for m,d in runs.items() if 'identical' not in d],round(time.monotonic()-now,2),flush=True)
