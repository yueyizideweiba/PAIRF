"""Post-hoc, read-only diagnostic on the five pre-existing episodes with incident edges.
The edge and event times are used only by the observer, never by select27.
"""
import os,json,sys,inspect,gzip
from pathlib import Path
import numpy as np,pandas as pd
B=Path(__file__).resolve().parent
old=B/'../prior'
cases=pd.read_csv(old/'incidents.csv',dtype={'scenario':str}).query('logged_contact==1')
def simulate():
    from fast5 import setup
    setup()
    import audit9
    sys.modules['pairs5']=audit9
    import local27 as q
    rows=[]
    def record(self,keys,ok,old,varying,varying15,result):
        loc=[k for k,x in enumerate(keys) if x and x[:2]==tuple(pair)]
        rows.append([self._current_step,int(bool(loc)),int(ok.sum()),int((ok&old).sum()),int(varying[:,loc].any()),int(varying15[:,loc].any()),int(result['matched'][2]!=result['without'][2])])
    src=inspect.getsource(q.select27)
    assert src.count(' self.ledger.append(result)')==1
    src=src.replace(' self.ledger.append(result)',' record(self,keys[ne:],ok,old,varying,varying15,result)\n self.ledger.append(result)')
    scope={**vars(q),'record':record}
    exec(src,scope);q.select27=scope['select27']
    # Include the actual PDM and PPO switch times, so that unexecuted candidates are not counted.
    scope2=vars(q)
    exec(q.trialcode.replace('commands=[]','commands=[]; recorded=[]').replace('commands.append(p.pdm.ledger[-1])','commands.append(p.pdm.ledger[-1]);recorded.append(t)').replace("out['close']=close","out['times']=recorded;out['close']=close"),scope2)
    for a in cases.itertuples(index=False):
        out=Path(f'results/{a.j}_audit_idm.json')
        if out.exists():continue
        pair=(a.i,a.k);rows.clear()
        batch={}
        for m in ['matched','without','direct','ego','nested']:
            if m in batch: continue
            rows.clear()
            z=q.trial(a.j,m,'idm')
            assert z['scenario']==a.scenario
            z['observer']=rows.copy()
            batch[m]=z
            for k,h in z.get('reuse',{}).items():
                if k not in batch:batch[k]=dict(z,method=k,identical=m,**h)
        out.write_text(json.dumps(batch))
        print(a.j,[(m,z['events'],z.get('identical')) for m,z in batch.items()],flush=True)

def summarize(replay):
    path=B/'incidents.jsonl.gz'
    if replay:records=dict(map(json.loads,gzip.open(path,'rt')))
    else:
        records={a.j:json.loads(Path(f'results/{a.j}_audit_idm.json').read_text()) for a in cases.itertuples(index=False)}
        with gzip.open(path,'wt') as f:
            for j,z in records.items():f.write(json.dumps([j,z],separators=(',',':'))+'\n')
    out=[]
    for a in cases.itertuples(index=False):
        for m,z in records[a.j].items():
            assert z['method']==m
            t=z['events'].get(f'{a.i}-{a.k}',z['steps']+1)
            v=pd.DataFrame(z['observer'],columns='step scored n n15 v v15 diff'.split())
            v=v[v.step<t]
            w=v[v.step.isin(z['times'])]
            out.append(dict(j=a.j,scenario=a.scenario,method=m,i=a.i,k=a.k,prior_frame=a.step,contact_frame=-1 if t>z['steps'] else t,ego_hit=z['hit'],goal=z['goal'],offroad=z['road'],n_contacts=len(z['events']),all_options=(v.n>1).sum(),all_vary=v.v.sum(),executed_options=(w.n>1).sum(),executed_options15=(w.n15>1).sum(),executed_vary=w.v.sum(),executed_vary15=w.v15.sum(),executed_changes=w['diff'].sum()))
    x=pd.DataFrame(out)
    file=B/'incidents.csv'
    if replay:assert x.to_csv(index=False)==file.read_text()
    else:x.to_csv(file,index=False)
    print(x.query("method=='matched'").to_string(index=False))
if __name__=='__main__':
    replay='--replay' in sys.argv
    if not replay:simulate()
    summarize(replay)
