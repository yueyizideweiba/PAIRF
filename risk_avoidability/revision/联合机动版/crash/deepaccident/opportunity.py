"""Oracle census of the action library for diagnosis. This file is never used by the planner."""
from pathlib import Path
import pandas as pd
rows=[]
for prefix in ('','confirm/'):
    opts=pd.read_csv(prefix+'actions.csv.gz')
    picks=pd.read_csv(prefix+'candidate.csv.gz')
    key=['uid','ego','early','delay']
    selected=picks.set_index(key+['method'])
    for k,g in opts[opts.kind=='mutual'].groupby(key):
        base=g[(g.b==0)|(g.l==0)]
        full=selected.loc[k+('spread_rear_full',)]
        paired=selected.loc[k+('spread_paired_full',)]
        direct=selected.loc[k+('spread_ego_direct',)]
        rows.append(dict(split='confirm' if prefix else 'val',**dict(zip(key,k)),nlegal=len(g),
            ncombo=len(g)-len(base),only_combo=int(g.hit.min()<base.hit.min()),
            safe_actions=' '.join(map(str,g.loc[g.hit==0,'index'].values)),
            chosen=int(full['index']),hit=int(full.hit),gap=full.min_gap,
            direct=int(direct['index']),direct_hit=int(direct.hit),direct_gap=direct.min_gap,
            paired=int(paired['index']),paired_hit=int(paired.hit),paired_gap=paired.min_gap,
            changed=int(direct['index']!=paired['index']),paired_added=int(direct.hit<paired.hit),paired_removed=int(direct.hit>paired.hit)))
tab=pd.DataFrame(rows)
tab.to_csv('opportunity.csv',index=False)
print(tab.groupby(['split','early','delay'])[['only_combo','changed','paired_added','paired_removed']].sum())
