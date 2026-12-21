from rank4 import *
from analysis3 import ci
a=pd.read_csv(o/'rank4.csv.gz')
r=[]
for name,g in a.groupby('split'):
 for key in ['w','score']:
  y=g.hit.astype(float).values
  s=g[key].values;t=g.stable.values
  r.append([name,key,len(y),int(y.sum()),g.rec.nunique(),ap(y,s),ap(y,t),*ci(s,t,y,pd.factorize(g.rec)[0])])
  print(r[-1],flush=True)
pd.DataFrame(r,columns='sample method n pos groups ap baseline low hi'.split()).to_csv(o/'rankci4.csv',index=False)
