"""Post-simulation exposure audit for every incident, plus example 7177.
Does not provide event or vehicle labels to the selector."""
import json,os,sys,gzip,inspect
from pathlib import Path
import numpy as np,pandas as pd
B=Path(__file__).resolve().parent
def audit(job):
    from fast5 import setup
    setup()
    import audit9
    sys.modules['pairs5']=audit9
    import local25 as q
    # Add a read-only observer to every call, without altering inputs or actions.
    body=inspect.getsource(q.select21)
    body=body.replace(' self.ledger.append(result)',''' watch(self._current_step,keys[ne:],act,ok,N,P,D,f,cost,result)
 self.ledger.append(result)''')
    rows=[]
    def watch(step,keys,act,ok,N,P,D,f,cost,result):
        chosen,base=result['matched'][2],result['without'][2]
        rows.append((step,keys,act,ok,N,P,D,f,cost,chosen,base))
    scope={**vars(q),'watch':watch}
    exec(body,scope)
    q.select21=scope['select21']
    records=list(map(json.loads,gzip.open(B/'records.jsonl.gz','rt')))
    output=[]
    for j,bg,_,v in records:
        if not v['matched']['events'] and j!=7177:continue
        links=[(tuple(map(int,p.split('-'))),t) for p,t in v['matched']['events'].items()] if j!=7177 else [((9,12),71)]
        rows.clear()
        got=q.trial(j,'matched',bg)
        for k in ('hit','road','steps','goal','events','used','decisions','close','stats'):
            assert got[k]==v['matched'][k],(j,k)
        for pair,t in links:
            relevant=visible=sensitive=switched=0
            for step,keys,act,ok,N,P,D,f,cost,a,b in rows:
                if step>=t:continue
                loc=[k for k,qkey in enumerate(keys) if qkey and qkey[:2]==pair]
                relevant+=int(ok.sum()>1)
                visible+=int(bool(loc))
                sensitive+=int(act[:,loc].any())
                switched+=int(a!=b)
                if j==7177 and step==14:
                    scores=[(i,int(i==a),int(i==b),f[i],cost[i],N[i],P[i],D[i],f[i]+cost[i]+N[i],f[i]+cost[i]+N[i]+P[i]) for i in np.where(ok)[0]]
                    pd.DataFrame(scores,columns='index chosen without_chosen f cost N P D loss_noP loss_full'.split()).to_csv(B/'case7177.csv',index=False)
            output.append([j,v['matched']['scenario'],*pair,t,int(j!=7177),relevant,visible,sensitive,switched])
    df=pd.DataFrame(output,columns='j scenario i k step logged_contact multiple_proposals edge_scored edge_variable P_changes'.split())
    print(df.to_string(index=False));df.to_csv(B/'incidents.csv',index=False)
if __name__=='__main__':audit(None)
