from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest
out=Path(__file__).resolve().parent/'study'
def loop(seed):
    a={}
    for m in ['hold','idm','cv','basic','map','pair','brake','hard','legacy','nopair','full']:
        folder='newloop' if m in ['hold','idm','cv','basic','map','pair'] else 'conditional'
        z=pd.concat([pd.read_csv(out/folder/f'{seed}_512_18_{k}_{"pair" if m=="full" else m}.csv') for k in ('merge','cross')],ignore_index=True)
        assert not z.duplicated(['case','kind']).any() and len(z)==1024
        a[m]=z
    return a
def paired(x,y):
    x=np.array(x,bool);y=np.array(y,bool);b=(x&~y).sum();c=(~x&y).sum()
    return b,c,binomtest(b,b+c).pvalue if b+c else 1.
def bench():
    res=[];allsets=[]
    for rep,seeds in enumerate([(71357,65213),(90451,90217)]):
        a,b=map(loop,seeds)
        for m,u in a.items():
            v=b[m];z=pd.concat([u,v],ignore_index=True)
            d=pd.concat([a['full'],b['full']],ignore_index=True)
            h=pd.concat([a['hold'],b['hold']],ignore_index=True)
            introduced=(z[['front','rear','other']]&~h[['front','rear','other']]).any(axis=1)
            res.append([rep,m,u.hit.sum(),v.hit.sum(),z.hit.sum(),z.ego.sum(),z.bg.sum(),z.success.sum(),z.steer.sum(),z.effort.mean(),introduced.sum(),*paired(z.hit,d.hit)])
            allsets.append(z.assign(run=rep,name=m))
    tab=pd.DataFrame(res,columns='rep m ordinary pressure hit ego bg success steer effort new gained lost p'.split())
    tab.to_csv(out/'loop_summary.csv',index=False)
    print(tab.to_string(index=False))
    for seed in [90451,90217]:
        a=loop(seed)
        for k in ['merge','cross']:
            d=a['full'];z=a['brake']
            print(seed,k,'brake only failed',d[(d.kind==k)&z.ego&d.success&d.steer&(z.stop>42)].case.values[:9])
            print('nopair only failed',d[(d.kind==k)&a['nopair'].ego&d.success].case.values[:6],'full only failed',d[(d.kind==k)&a['nopair'].success&d.ego].case.values[:6])
if __name__=='__main__':bench()
