"""Does a lower background count conceal transfers between pairs?
Episode-level switches on first events, with explicit same-tick ties.
"""
import pandas as pd, numpy as np
from pathlib import Path
from scipy.stats import binomtest
root=Path(__file__).resolve().parent
rows=[]
for tag in ['factor','new','independent','turn','qtest','qrep','side']:
    df=pd.concat([pd.read_csv(p) for p in sorted((root/'results').glob(tag+'_*.csv.gz'))])
    keys=['kind','seed','case']
    group={k:x.set_index(keys).sort_index() for k,x in df.groupby('mode')}
    lead={'factor':'all','turn':'adaptfull','qtest':'queue','qrep':'queue','side':'side'}.get(tag,'adapt')
    a=group[lead]
    h=group['hold']
    for name,b in group.items():
        if name==lead:continue
        assert a.index.equals(b.index)
        ego=['front','rear','other'];bg=['FR','FC','RC']
        assert (a.ego==a[ego].any(axis=1)).all()
        assert (a.bg==a[bg].any(axis=1)).all()
        for part,flag in [('all',np.ones(len(a),bool)),('clear',~h.hit),('ego_before',h.ego & ~h.bg),('bg_before',h.bg)]:
            u,v=a[flag],b[flag]
            if not len(u):continue
            def count(z):return int(z.sum())
            def switched(k):return count((u[k]!=v[k]).any(axis=1))
            def lost(k):return count(~u[k]&v[k])
            def gained(k):return count(u[k]&~v[k])
            rows.append(dict(batch=tag,subset=part,method=lead,comparator=name,n=len(u),
               ego_lost=lost('ego'),ego_gained=gained('ego'),ego_pairs_changed=switched(ego),
               ego_time_or_pair_changed=count((u[ego]!=v[ego]).any(axis=1) | (u.ego & v.ego & (u.stop!=v.stop))),
               bg_lost=lost('bg'),bg_gained=gained('bg'),bg_pairs_changed=switched(bg),
               obs_lost=lost('hit'),obs_gained=gained('hit'),coincident=count(u.bg&u.ego),
               p_bg=binomtest(lost('bg'),lost('bg')+gained('bg')).pvalue if lost('bg')+gained('bg') else 1,
               bghit_A=count(u.bg),bghit_B=count(v.bg),clear_lost=lost('success'),clear_gained=gained('success')))
out=pd.DataFrame(rows)
out.to_csv(root/'transition25.csv',index=False,float_format='%.7g')
print(out.query("comparator=='ref' or (batch=='factor' and comparator in ('alldrop','allraw','alltailraw'))").to_string(index=False))
