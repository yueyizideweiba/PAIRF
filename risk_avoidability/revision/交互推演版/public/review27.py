"""Count alternative decisions on the original PAIRF trajectories only."""
from pathlib import Path
import sys
import pandas as pd
B=Path(__file__).resolve().parent
src=B.parent/'review/decisions'
a=pd.concat([pd.read_csv(f) for f in sorted(src.glob('*.csv.gz'))],ignore_index=True)
assert not a.duplicated(['kind','seed','case','tick']).any()
assert (a.direct==a['mean']).all() and a.max_bias.max()<1e-9
cols='sensitive multi positive new_diff overlap_bias premium_diff direct_diff mean_diff rawtail_diff drop_diff'.split()
a['has_choice']=a.eligible>1
a['n']=1
a['changed']=a.ego!=a.paired
cols=['n','has_choice','changed']+cols
out=[]
for grouping,frame in [('frames',a),('episodes',a.groupby(['kind','seed','case'],as_index=False)[cols].max())]:
    g=frame.groupby('kind')[cols].sum()
    g.loc['total']=g.sum()
    g.insert(0,'units',grouping)
    out.append(g.reset_index())
df=pd.concat(out,ignore_index=True)
print(df.to_string(index=False))
path=B/'review.csv'
if '--replay' in sys.argv:assert path.read_text()==df.to_csv(index=False)
else:path.write_text(df.to_csv(index=False))
