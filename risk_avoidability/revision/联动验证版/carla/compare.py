"""Paired summaries for fixed, deliberately stressful initial states. No iid p-values."""
import pandas as pd, numpy as np, sys
from pathlib import Path
p=Path(__file__).parent
u=pd.concat([pd.read_csv(p/k) for k in ['grid.csv','alt.csv']])
assert not u.duplicated(['id','mode']).any() and u.groupby('id').size().eq(7).all()
assert len(u)==1512
initial=u.groupby('id')[['front','rear','tail','v0','v1','v2','v3']].agg(lambda s:s.max()-s.min()).max()
print('max initial differences',initial)
for m in ['ego','noP','instant_off','instant','full','bg','mean']:
 v=u[u['mode']==m].set_index('id')
 target=u[u['mode']=='mean'].set_index('id')
 print(m,'any',v.contact.sum(),'ego',v.ego.sum(),'rear',v.RT.sum(),'by delay',v.groupby("d1").RT.sum().tolist(),'travel',round(v.travel.mean(),3),'mean-gap',round(v.minRT.mean(),3),'vs. mean','changed cmd',sum(v.commands!=target.commands),'cleared',sum(v.RT>target.RT),'new',sum(v.RT<target.RT),'end vmax',v.end_speed.max())
print('by initial speeds')
print(u.pivot_table(index='v',columns='mode',values='RT',aggfunc='sum'))
print('by tail gaps')
print(u.assign(tail=u['tail'].round(2)).pivot_table(index='tail',columns='mode',values='RT',aggfunc='sum'))
