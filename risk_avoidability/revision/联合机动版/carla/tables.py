from pathlib import Path
import numpy as np,json,gzip,csv,itertools
from collections import Counter
from scipy.stats import binomtest
import pandas as pd

def analyze(root):
    raw=[]
    for p in sorted(Path(root).glob('*/*.json.gz')):
        z=json.load(gzip.open(p))
        events=sorted((e[0]-z['log'][0]['frame'],''.join(sorted(e[1:3]))) for e in z['collisions'])
        pairs={p for k,p in events}
        hit=events[0][0] if events else 136
        raw.append(dict(scene=p.parent.name,mode=z['mode'],EX=int('EX' in pairs),EY=int('EY' in pairs),EA=int('AE' in pairs),
            all=int(bool(pairs)),ego=int(any('E' in x for x in pairs)),
            other=int(any('E' not in x and len(x)==2 for x in pairs)),static=int(any('static' in x for x in pairs)),
            first=events[0][1] if events else '',contact_time=hit*.05 if events else None,
            crossed=int(not events and z['log'][-1]['pos'][0]>= (25 if z['spec']['poses'][0][0]=='right' else 30)),
            lat=int(any(abs(t['err'][0])>1 for t in z['log'][:hit])),
            origin=z['log'][0]['xyz']))
    a=pd.DataFrame(raw)
    for x,g in a.groupby('scene'):
        assert np.ptp(np.array(g.origin.tolist()),0).max()<1e-6,x
    b=a.groupby('mode')[['all','ego','EX','EY','EA','other','static','crossed','lat']].sum()
    b['total']=a.groupby('mode').size()
    print(root,b)
    print('full failures',a[(a['mode']=='full')&(a['all']==1)][['scene','first','contact_time']])
    b.to_csv(root+'_table.csv')
    wide=a.pivot(index='scene',columns='mode',values='all')
    pairs=[]
    for m in wide:
        if m=='full': continue
        flip=(wide[m]-wide.full).to_numpy()
        prevented=(flip>0).sum(); new=(flip<0).sum()
        draws=np.random.default_rng(32).choice(flip,(10000,len(flip)),replace=True).mean(1)
        low,high=np.quantile(draws,[.025,.975])
        pairs.append(dict(reference=m,prevented=prevented,new=new,unchanged=len(flip)-new-prevented,delta=flip.mean(),low=low,high=high,p=binomtest(prevented,new+prevented).pvalue if new+prevented else 1.))
    print(pd.DataFrame(pairs));pd.DataFrame(pairs).to_csv(root+'_paired.csv',index=False)
    a.drop(columns='origin').to_csv(root+'_events.csv',index=False)
if __name__=='__main__':
    import sys
    for stage in sys.argv[1:] or ('show','study','confirm','revisit','examples'):analyze(stage)
