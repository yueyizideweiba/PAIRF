"""After primary evaluation, measure whether a single different proposal propagates to collision."""
import os,sys,inspect,json,pandas as pd,numpy as np,hashlib,random
from pathlib import Path
from fast5 import setup
setup()
import audit9
sys.modules['pairs5']=audit9
import adapt,local27 as q
B=Path(__file__).parent
text=(B/'local27.py').read_text()
a=text.index("def select27(");b=text.index("def extend(")
# Wrap the frozen guarded rule. No new selection if no legitimate alternative was offered.
wrap=inspect.getsource(adapt.build)
p=wrap.index("    exec(code,vars(base))")
js=wrap[:p].replace("inspect.getsource(base.select27)", repr(text[a:b]))+"    return code\n"
scope=vars(adapt).copy();exec(js,scope)
code=scope['build']().replace(' self.ledger.append(result)',''' audit(self,ok,choices,h,z,a,N,P,D,reward,f)
 self.ledger.append(result)''').replace(' return result[self.variant][2]',''' if self._current_step==override[0]:
    assert ok[override[1]]
    return override[1]
 return result[self.variant][2]''')
def audit(self,ok,choices,h,z,a,N,P,D,reward,f):
 t=self._current_step
 if t in [3,4,36,37,38]:
    for i in np.flatnonzero(ok):
        logs.append(dict(t=t,i=int(i),guard=choices[0],r=a,h=int(h),best=z,speed=self._vel_array[i],off=self._off_array[i],
               f=f[i],cost=.04*(reward[z]-reward[i]),N=N[i],P=P[i],D=D[i],same=bool(self._off_array[i]==self._off_array[a])))
q.audit=audit;exec(code,vars(q))
j=12039
def trial(t,i):
 global logs
 logs=[];q.override=(t,i)
 z=q.trial(j,'guard','idm')
 return z
base=trial(-1,-1)
expected=json.load(open('results/12039_pair_idm.json'))['guard']
assert base==expected
trials=pd.DataFrame(logs)
if int(sys.argv[1])==0:trials.to_csv(B/'probe_actions.csv',index=False)
dest=Path('probe');dest.mkdir(exist_ok=True)
offset,n=map(int,sys.argv[1:])
for q1 in trials.iloc[offset::n].itertuples():
 if Path(f"probe/{q1.t}_{q1.i}.json").exists():continue
 z=trial(q1.t,q1.i) if q1.i!=q1.guard else base
 out={k:z[k] for k in ('road','hit','goal','steps','events','close')}
 (dest/f'{q1.t}_{q1.i}.json').write_text(json.dumps(out))
 print(q1.t,q1.i,q1.guard,q1.same,z['hit'],z['road'],z['goal'],z['events'],flush=True)
