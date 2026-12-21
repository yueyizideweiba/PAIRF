"""Sensitivity to persistent speed targets at eligible local replans with no change of lateral goal."""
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
code=scope['build']().replace(' return result[self.variant][2]',' return alternative(self,ok,a,active,result[self.variant][2])')
def alternative(self,ok,a,active,choice):
   t=int(self._current_step)
   eligible=np.flatnonzero(ok & (self._off_array==self._off_array[a]))
   assert a in eligible
   v=self._vel_array
   pick=choice
   if target is not None and (not only_active or active):
       pick=int(eligible[np.argmin(np.abs(v[eligible]-target))])
   traces.append([t,int(active),len(eligible),int(choice),int(pick),float(v[pick]),float(v[choice])])
   return pick
q.alternative=alternative
exec(code,vars(q))
rows=[];hist=[]
for only_active in (True, False):
 for target in (None,0,5,8,10,12,15,20,25,30):
   traces=[]
   result=q.trial(12039,'guard','idm')
   if target is None:
       assert result==json.load(open('results/12039_pair_idm.json'))['guard']
   flag='responsive' if only_active else 'all'
   policy='base' if target is None else target
   rows.append([flag,policy,len(traces),sum(x[3]!=x[4] for x in traces),
                result['hit'],result['goal'],result['road'],result['steps'],json.dumps(result['events'],sort_keys=True)])
   hist.extend([[flag,policy,*r] for r in traces])
   print(rows[-1],flush=True)
pd.DataFrame(rows,columns='scope target local choices_changed hit goal road steps events'.split()).to_csv(B/'multistep.csv',index=False)
pd.DataFrame(hist,columns='scope target step active eligible chosen probe speed original'.split()).to_csv(B/'multistep_trace.csv',index=False)
