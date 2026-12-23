"""Offline audit of the single apparently successful open-loop pulse in map 14001.
Use prior control until t=1.2s, log hypotheses without acting, then continue in IDM.
"""
from pathlib import Path
import hashlib
from execute32 import *
import paired32 as alg
from continued import run
base=Path(__file__).parent
orig_commands=alg.first_commands
orig_rank=alg.rank

def extended_commands(base,speed,length,step):
    actions=orig_commands(base,speed,length,step)
    if step<8:
        for pos in (14,29):
            actions[pos,0]=max(-speed[pos]/.4,-1.)
            actions[pos,1]=np.clip(base[pos,1]-.12,-1.,1.)
    else:
        actions[[14,29]]=base[[14,29]]
    return actions

def audit(q,own,road,goal,edges,active,progress):
    selected,log=orig_rank(q,own,road,goal,edges,active,progress)
    out={m:0 for m in alg.POLICIES}
    global step
    if step==12:
        for index in range(30):
            target=[t for (i,l,t),v in edges.items() if i==9 and l==11 and v[index]==1]
            a=dict(variant=variant,index=index%15,branch=index//15,ego_peak=max([v[index] for v in own.values()]+[0]),q=q[index],road=road[index],goal=goal[index],pair=(min(target)+13)*.1 if target else None,stop_step=active[:-1,index].sum()+12,selected=int(index%15==selected['joint']),allowed_number=log['multi'])
            rows.append(a)
        raise Complete()
    step+=1
    return out,log

class Complete(Exception):pass
rows=[]
for variant,length in [('fixed',24),('long',48),('long_pulse',48)]:
    step=0
    alg.H=length
    alg.rank=audit
    alg.first_commands=extended_commands if variant=='long_pulse' else orig_commands
    try:trial(14001,'idm','nominal')
    except Complete:pass
    else:raise RuntimeError('episode ended before intervention')
a=pd.DataFrame(rows)
a.to_csv(base/'prediction.csv',index=False)
print(a.query('index==14 or index==0').to_string(index=False))

# A separate comparison at each setting. End when all road users stop or t=9 s.
data=[]
for t in range(10,15):
    for length in (6,7,8,9,10):
        for steer in (-.14,-.13,-.12,-.11,-.10):
            trace=[]
            result=run(14001,t,-4.,steer,length,'9-11',trace)
            assert len(trace)==result['steps']
            result['cmd_sha256']=hashlib.sha256(np.array(trace,dtype='<f4').tobytes()).hexdigest()
            data.append(result)
d=pd.DataFrame(data)
d.to_csv(base/'robustness.csv',index=False)
ok=d.query('hit==0 and goal==1 and road==0 and target==0')
print('perturbation checks',len(d),'hit',d.hit.sum(),'offroad',d.road.sum(),'reached',d.goal.sum(),'contact-free',len(ok))
print(ok.to_string(index=False))
print("distinct sequences",d.cmd_sha256.nunique(),ok.cmd_sha256.nunique())
