import pandas as pd, numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
t=[]
for name in ['.','extended','anticipatory','continuous','confirmation']:
 d=root/name
 x=pd.concat([pd.read_csv(p,keep_default_na=False)for p in sorted((d/'results').glob('*.csv.gz'))])
 for s,g in x.groupby('suite'):
  m={method:f.set_index(['seed','case']).sort_index() for method,f in g.groupby('mode')}
  assert len(m['ego'])==2048
  for h in [75]+([113] if s>=5 else []):
   hold=m['hold'];clear=(hold['mask']==0)|(hold.stop>h)
   ego=m['ego'];em=ego['mask'].where(ego.stop<=h,0)
   for method,b in m.items():
    z=b['mask'].where(b.stop<=h,0);first=(z&7)!=0;other=z>=8
    sa=other&~first&(b.shadowStep>0)&(b.shadowStep<=h)
    t.append(dict(suite=s,mode=method,window=h*.08,n=len(g[g['mode']==method]),hold_free=int(clear.sum()),total=int((z>0).sum()),own=int(first.sum()),bg=int(other.sum()),induced=int((clear&other).sum()),added_E=int((first&((em&7)==0)).sum()),removed_E=int((~first&((em&7)>0)).sum()),ego_object_diff=int(((z&7)!=(em&7)).sum()),timing=int((first&((em&7)!=0)&(b.stop!=ego.stop)).sum()),shadow=int(sa.sum()),stopped=int((b.stalled>=50).sum()) if h==113 and s>=7 else None))
pd.DataFrame(t).to_csv(root/'windows.csv',index=False)
