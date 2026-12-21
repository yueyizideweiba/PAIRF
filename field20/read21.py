from pathlib import Path
import pandas as pd,numpy as np
from analysis5 import dif
from scipy.stats import binomtest
d=Path(__file__).parent/'study/x21'
def fetch(tag):
    allrows=[]
    for f in sorted(d.glob(tag+'_*_hold.csv')):
        label,k,seed,n,_=f.stem.split('_')
        h=pd.read_csv(f)
        for each in sorted(d.glob(f.stem.removesuffix('hold')+'*.csv')):
            t=pd.read_csv(each)
            assert len(t)==int(n) and t.case.eq(np.arange(len(t))).all() and t.kind.eq(k).all()
            assert (t.hit==(t.ego|t.bg)).all()
            assert (t.bg==(t.FR|t.FC|t.RC)).all()
            t['new']=t.bg&~h.hit
            t['clear']=~h.hit
            t['method']=each.stem.split('_')[-1]
            t['set']=tag;t['seed']=int(seed)
            allrows.append(t)
    return pd.concat(allrows,ignore_index=True)
mets=['hit','ego','bg','new','success']
def stats(tag,main='buffer',save=False):
 a=fetch(tag)
 allstats=[];paired=[];med=[]
 for kind,b in [('all',a),*list(a.groupby('kind'))]:
    methods={m:s.sort_values(['seed','case']).set_index(['seed','case']) for m,s in b.groupby('method')}
    for m,s in methods.items():
        if 'solo' not in methods or not s.index.equals(methods['solo'].index):continue
        d0=methods['solo']
        assert s.index.is_unique
        allstats.append([tag,kind,m,len(s),int(s.clear.sum()),*s[mets].sum().tolist(),int((~d0.ego&s.ego).sum()),int((s.changed>0).sum()),s.progress.mean(),s.effort.mean()])
        if main not in methods or not s.index.equals(methods[main].index) or not save:continue
        for item in mets:
            paired.append([tag,kind,m,main,item,*dif(s[item],methods[main][item])])
 cols=['set','kind','method','n','clear',*mets,'ego_added','changed','progress','effort']
 res=pd.DataFrame(allstats,columns=cols)
 print(res[res.kind=='all'].round(3).to_string(index=False))
 print(res[res.method.isin(['buffer','solo','bufferplain'])&res.kind.ne('all')].iloc[:,:11].to_string(index=False))
 if save:
    res.to_csv(d/f'{tag}.csv',index=False)
    stats=pd.DataFrame(paired,columns='set kind ref policy metric removed introduced delta_pp lo hi p'.split())
    stats.to_csv(d/f'{tag}_dif.csv',index=False)
    print(stats[(stats.kind=='all')&stats.ref.isin(['solo','bufferplain','bufferraw','exact'])&stats.metric.isin(['new','ego','hit'])].round(5).to_string(index=False))
 return a
if __name__=='__main__':
 import sys
 for tag in sys.argv[1:]:stats(tag,save=True)
