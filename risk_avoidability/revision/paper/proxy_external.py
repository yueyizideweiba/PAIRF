"""Transfer of the released current-state model to the observed driving proxy."""
from external_learned import features,load,dev,get_GSSM,files,out
from paired_study import J
import json
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score as ap
K=['ds','r','e','f']
def run():
    rows=[];x=[];gaps=[]
    for path in files():
        cs=json.loads(path.read_text())['cases']
        ds,r=cs[0]['dataset'],cs[0]['recording']
        obs=[(c['ego'],v['frame'],v['ids']) for c in cs for v in c['rows']]
        _,cur=J.read(ds,r,{t for _,t,_ in obs})
        es,os=zip(*[(cur[t][e],cur[t][i]) for e,t,ids in obs for i in ids])
        u,s=features(es,os,ds=='highD')
        x.append(u);gaps.append(s)
        rows.extend((ds,r,e,t,len(ids)) for e,t,ids in obs)
    q=get_GSSM([np.concatenate(x),np.concatenate(gaps)],load('SafeBaseline'),dev)[2]
    a=pd.DataFrame(rows,columns=K+['n'])
    a['GSSM']=np.maximum.reduceat(q,a.n.cumsum().values-a.n.values)
    p=pd.read_csv(out/'proxy.csv.gz').merge(a,on=K,validate='1:1')
    assert len(p)==20804
    ref=pd.read_csv(out/'gssm.csv.gz').query("split=='original'").merge(p,on=K,validate='1:1')
    assert len(ref)==13125
    np.testing.assert_allclose(ref.SafeBaseline,ref.GSSM,atol=.003)
    p[K+['label','GSSM']].to_csv(out/'proxy_gssm.csv.gz',index=False)
    rows=[]
    for ds,d in p.groupby('ds'):
        rows.append([ds,len(d),int(d.label.sum()),*[ap(d.label,d[m]) for m in ['GSSM','ru','conditional','block','s_ttc_qtp','ours']]])
    tab=pd.DataFrame(rows,columns='ds size positive GSSM ru conditional block s_ttc_qtp ours'.split())
    tab.to_csv(out/'proxy_by_domain.csv',index=False)
    print(tab.round(4).to_string(index=False));print(tab.mean(numeric_only=True))
if __name__=='__main__':run()
