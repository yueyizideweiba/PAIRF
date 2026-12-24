from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
read=lambda n:pd.read_csv(root/n)
data=read('predictions.csv.gz')
rows=[]
for g,t in data.groupby('group'):
    def precision(x):
        agg=t.groupby(x).hit.agg(['size','sum']).sort_index(ascending=False).cumsum()
        return t.loc[t.hit,x].map(agg['sum']/agg['size'])
    a=precision('w'); b=precision('peak'); diff=a-b
    rows.append([g,len(a),a.mean(),b.mean(),(diff==0).sum(),(diff>0).sum(),(diff<0).sum(),diff.clip(lower=0).mean(),diff.clip(upper=0).mean()])
ap=pd.DataFrame(rows,columns=['group','positives','AP_cumulative','AP_peak','equal','higher','lower','gain','loss'])
assert np.allclose(ap.AP_cumulative-ap.AP_peak,ap.gain+ap.loss)
print(ap.to_string(index=False))
ap.to_csv(root/'AP_decomposition.csv',index=False)
print("example difference",read("example.csv").cumulative.max()-read("example.csv").instant.max())
p=read('paired.csv').query("variant=='physical'")
assert all(p[p.method=='brake'].ci_low>0)
assert all(p[p.method=='exclusive'].ci_low==0)
key=['scope','batch','family','scene']
d=read('isolation.csv').query("scope == 'fresh'")
a=d[d.method=='one_responding'].set_index(key).sort_index()
b=d[d.method=='lean'].set_index(key).sort_index()
assert len(a)==96 and a.index.equals(b.index) and a.index.is_unique
assert a.neighbor.equals(b.neighbor) and b.ego.sum()==0
mask=a.ego.eq(1)
assert mask.sum()==17 and a.loc[mask,'pairs'].str.contains('EY').all()
assert (b.loc[mask,'contact']==0).all() and (b.loc[mask,'distance_m']>=45).all()
assert a.loc[mask,'turn_dir'].ne(0).all()
out=pd.concat([v[['turn_dir','pairs','distance_m','strong_brake','ego','neighbor','done','first_pairs']].add_prefix(k) for k,v in [('primary_',a),('multi_',b)]],axis=1)
out['avoided']=mask
out['target_change']=np.select([b.turn_dir==0,a.turn_dir*b.turn_dir<0,b.turn_dir==a.turn_dir],['no_lane_change','opposite','same'],default='new')
out.reset_index().to_csv(root/'paired_B.csv',index=False)
tbl=out[mask].groupby(['family','target_change']).size().to_dict()
assert tbl=={('middle','opposite'):10,('middle','no_lane_change'):1,('merge','no_lane_change'):2,('crossing','no_lane_change'):4},tbl
print(tbl)
pair=read('isolation_pairs.csv').query("scope == 'fresh'").set_index(key).sort_index()
assert pair.index.equals(out.index)
assert pair.before_ego.equals(a.ego) and pair.after_ego.equals(b.ego)
print('first divergence',pair[mask].groupby(['family','before_target','after_target']).size())
g=read('trials.csv')
for m,who,n,fam in [('no_gap','XY',7,'left'),('strict','EY',2,'crossing')]:
    q=g[(g.method==m)&(g.ego==1)]
    assert len(q)==n and q.family.eq(fam).all() and q.first_pairs.eq(who).all()
    assert (q.later==1).all() if m=='no_gap' else (q.ego_first==1).all()
assert not (g.method=='lean').any()
av=read('pairf_A.csv').iloc[0]
assert av['group']=='A' and av.method=='lean' and av.n==96
metrics=['contact','done','short','ego','neighbor','strong_brake','lateral']
x=av[metrics].to_numpy(dtype=int)
assert x.tolist()==[9,74,13,0,9,26,2] and sum(x[:3])==96
assert (read('isolation.csv').query("scope=='all' and method=='lean'")).empty
other=read('isolation.csv').query("scope=='all' and method=='one_responding'")
assert len(other)==len(a)==len(b)==96
ref=other[metrics].sum()+a[metrics].sum()
full=x+b[metrics].sum()
assert ref.tolist()==[62,104,26,35,27,48,15]
assert full.tolist()==[24,144,24,0,24,54,7]
assert (g[g.method=='split'][metrics].sum()-x).tolist()==[3,-8,5,0,3,3,0]
print('Both groups, counts only:')
print(pd.DataFrame({'primary':ref,'PAIRF':full}))
t=data[data.group=='extra'].copy()
for k in ['peak','w']:
    a=t.groupby(k).hit.agg(['size','sum']).sort_index(ascending=False).cumsum()
    t[k+'_precision']=t[k].map(a['sum']/a['size'])
    t[k+'_neg']=t[k].map(a['size']-a['sum'])
d=t[t.hit & (t.w_precision<t.peak_precision)]
assert len(d)==29 and (d.w_neg>d.peak_neg).sum()==25
t[t.hit].to_csv(root/'extra_positive.csv',index=False)
print('Checked 139 positives, the A summary, 96 B pairs and both safety checks.')
