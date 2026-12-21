"""Cross-model diagnostics independent of the pairing objective."""
from pathlib import Path
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
import numpy as np
import pandas as pd
root=Path(__file__).parent/'study'
def cross():
    k=['ds','r','e','f']
    z=pd.concat([pd.read_csv(f) for f in sorted((root/'fullsix').glob('*.csv'))])
    a=pd.concat([pd.read_csv(f).iloc[::20] for f in sorted((root/'audited').glob('*.csv.gz'))])
    m=a.query('not site').merge(z,on=k,validate='1:1')
    assert len(m)==13125
    six=pd.concat([pd.read_csv(f).assign(ds=f.stem.split('_')[0],r=int(f.stem.split('_')[1])) for f in sorted((root/'fullsix').glob('*.pred'))])
    eight=pd.read_csv(root/'forecast.csv.gz').query('not site').rename(columns={'id':'i'})
    j=six.merge(eight,on=k+['i'],validate='1:1',suffixes=['6','8'])
    print('models overlap',len(j),len(eight),len(six));print(j[['off06','off16','off08','off18']].sum())
    print('cross events',m.hit.sum())
    tab=[]
    for key in ['raw','gated','w0','w','peak','glr']:
        tab.append([key,len(m),ap(m.hit,m[key]),auc(m.hit,m[key])])
    v=pd.DataFrame(tab,columns=['key','count','AP','AUC'])
    print(v);v.to_csv(root/'cross.csv',index=False)
    size=m.groupby(['ds','r']).ngroup().to_numpy()
    g=int(size.max()+1)
    res=[]
    for u in np.random.default_rng(37).multinomial(g,np.ones(g)/g,2000):
        res.append(ap(m.hit,m.w,sample_weight=u[size])-ap(m.hit,m.gated,sample_weight=u[size]))
    print('difference',np.quantile(res,[.025,.975]))
if __name__=='__main__':cross()
