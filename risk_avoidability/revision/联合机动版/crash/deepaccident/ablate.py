from check import *
from evaluate import read
from margin import *
import sys
def run():
    s=data('screen')
    a=data('actions')
    out=[]
    for r in s[s.code=='ok'].itertuples():
        hist=read(r.uid);hist=hist[hist.f<=r.n0]
        aa=a[(a.uid==r.uid)&(a.ego==r.ego)&(a.n0==r.n0)]
        q=aa[aa.delay==.7].set_index('index').reindex(range(20))
        valid=q.hit.notna().values
        F,H=q.risk.fillna(1.).values,q.increment.fillna(1.).values
        choices=reselect(hist,r.ego,valid,F,H)
        for method,(k,fr,p,fh,cr) in choices.items():
            for row in aa[aa['index']==k].to_dict('records'):
                out.append(dict(**row,method=method,F=fr,H=p,F0=fh,rear=cr))
    return pd.DataFrame(out)
if __name__=='__main__':
    z=run();z.to_csv('candidate.csv.gz',index=False)
    print(z[z.kind=='mutual'].groupby(['method','early','delay']).hit.sum().unstack([1,2]).to_string())
