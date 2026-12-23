import pandas as pd,numpy as np,os
from pathlib import Path
def read(folder):
 z=pd.concat([pd.read_csv(p,keep_default_na=False)for p in Path(folder).glob('*.csv.gz')])
 h={k:q.set_index(['suite','seed','case']).sort_index() for k,q in z.groupby('mode')}
 for k,q in h.items():
    q['ego']=(q['mask']&7)>0;q['other']=q['mask']>=8;q['total']=q['mask']>0;q['new']=q.other&(h['hold']['mask']==0);q['hardbrake']=q.hard>=3.9999
 return h
