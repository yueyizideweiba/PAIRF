"""Secondary continuous clearance endpoint for paired branches."""
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import binomtest
out=[]
for stage in ['diagnostic','after','previous','mixed']:
    x=pd.read_csv(stage+'.csv')
    for metric in ['ego_gap','min_gap','passage','peak','done']:
        wide=x.pivot(index='scene',columns='mode',values=metric)
        for mode in ['reduced','gated']:
            pair=wide[['full',mode]].dropna()
            delta=pair.full-pair[mode]
            g=(delta>1e-4).sum();l=(delta<-1e-4).sum()
            ci=np.quantile(np.random.default_rng(32).choice(delta,(10000,len(delta))).mean(1),[.025,.975])
            out.append(dict(stage=stage,reference=mode,endpoint=metric,n=len(pair),compare=pair[mode].mean(),full=pair.full.mean(),delta=delta.mean(),low=ci[0],high=ci[1],gain=g,loss=l,p=binomtest(g,g+l).pvalue if g+l else 1.))
df=pd.DataFrame(out)
df.to_csv('continuous.csv',index=False,float_format='%.6f')
print(df[df.reference=='reduced'].to_string(index=False))
