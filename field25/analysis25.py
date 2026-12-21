"""Paired analysis of the first contact. Comparisons are within the same starting states."""
import numpy as np,pandas as pd
from scipy.stats import binomtest
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
for name in sys.argv[1:]:
 expected={'dev':18,'independent':18,'new':18,'factor':10,'turn':18,'qtest':18,'qrep':18,'side':8};assert len(list((root/'results').glob(name+'_*.csv.gz')))==expected[name]
 raw=pd.concat([pd.read_csv(f) for f in sorted((root/'results').glob(name+'_*.csv.gz'))])
 assert not raw.duplicated(['case','kind','mode']).any()
 keys=['kind','seed','case']
 raw['driver']=np.select([raw.kind.isin('distance stagger recheck both'.split()),raw.kind.str.startswith('soft')],['distance','smooth'],'idm')
 raw['reselected']=raw.changed>0
 assert (raw.hit==(raw.ego|raw.bg)).all()
 assert (raw.bg==(raw.FR|raw.FC|raw.RC)).all()
 data=[];paired=[]
 rng=np.random.default_rng(522271)
 for group,df in [('all',raw),*raw.groupby('driver'),*[('case_'+i,d) for i,d in raw.groupby('kind')]]:
    results={p:d.set_index(keys).sort_index() for p,d in df.groupby('mode')}
    lead={'factor':'all','turn':'adaptfull','qtest':'queue','qrep':'queue','side':'side'}.get(name,'adapt')
    ref=results[lead]
    for m,b in results.items():
        assert ref.index.equals(b.index)
        assert (b.new==(b.bg&~results['hold'].hit)).all()
        q=['trust0','hit','ego','bg','new','reselected','success','added','saved','FR','FC','RC']
        data.append(dict(group=group,mode=m,n=len(b),**b[q].sum().to_dict()))
        if m in ('hold',lead):continue
        for metric in ['hit','ego','bg','new','success','new_pairs']:
            if metric=='new_pairs':
                a0,b0=(v[['FR','FC','RC']].to_numpy() for v in (ref,b))
                loss=(~a0&b0).any(1);gain=(a0&~b0).any(1)
            else:loss=~ref[metric]&b[metric];gain=ref[metric]&~b[metric]
            x,y=int(loss.sum()),int(gain.sum())
            n=len(b)
            both=int((loss&gain).sum())
            sample=rng.multinomial(n,[(x-both)/n,(y-both)/n,1-(x+y-2*both)/n],size=20000)
            lo,hi=np.quantile(100*(sample[:,1]-sample[:,0])/n,[.025,.975])
            paired.append(dict(group=group,method=lead,contrast=m,metric=metric,n=n,removed=x,introduced=y,both=both,pp=100*(y-x)/n,lo=lo,hi=hi,p=binomtest(x-both,x+y-2*both).pvalue if x+y>2*both else 1))
 a=pd.DataFrame(data);p=pd.DataFrame(paired)
 for label,df in [('counts',a),('paired',p)]:df.to_csv(root/(name+'_'+label+'.csv'),index=False,float_format='%.8g')
 print(a[~a.group.str.startswith('case_')].iloc[:,:12].to_string(index=False))
 print(p[(p.group=='all')&p.metric.isin(['ego','new','hit','new_pairs'])].round(4).to_string(index=False))
