from evaluate import *
from read_data import parse,short
import json,sys
from pathlib import Path
import pandas as pd
if __name__=='__main__':
 Path('out').mkdir(exist_ok=True)
 met=json.load(open('tracks/labels.json'))
 for ix,m in enumerate(met):
    if ix%2!=int(sys.argv[1]):continue
    print(m['uid'],flush=True)
    if 'none' in m['roles']:continue
    d=read(m['uid'])
    checks=[];results=[];actions=[]
    for i,r in enumerate(m['roles']):
        ego=m['ids'][r]
        target=m['ids'][m['roles'][1-i]]
        assert {ego,target}=={m['target1'],m['target2']}
        term=m['last']
        for early in [30,18]:
            check,res,audit=evaluate(d,m,ego,target,term-early,term,'mutual')
            checks.append(check);results.extend(res);actions.extend(audit)
    for outputs,name in zip((checks,results,actions),['screen','result','actions']):
        if outputs:pd.DataFrame(outputs).to_csv('out/'+name+'_'+str(ix)+'.csv',index=False)
