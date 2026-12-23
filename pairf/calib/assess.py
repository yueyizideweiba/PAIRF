"""Read-only recomputation from archived one-pair residual scores."""
from pathlib import Path
import pandas as pd,numpy as np,math,sys
D=Path(__file__).resolve().parent if len(sys.argv)==1 else Path(sys.argv[1])
parts=['cal','main','site','extra']
data=pd.concat([pd.read_csv(D/(f+'.csv.gz'),float_precision='round_trip') for f in parts],ignore_index=True)
assert not data.duplicated(['dataset','r','o']).any()
assert data.cv_min_dist.between(0,12).all()
assert np.isfinite(data[['w0','w30','L','truth','score']]).all().all()
assert (data.w30>=data.w0).all()
np.testing.assert_allclose(data.score,np.maximum(data.L-data.truth,0),atol=1e-13)
for d,wd in [(0,'w0'),(.3,'w30')]:np.testing.assert_array_equal(data.L<=d,data[wd]>=.05)
s=pd.read_csv(D/'recordings.csv')
assert not s.duplicated(['dataset','r']).any()
assert len(data[['dataset','r','part']].drop_duplicates().merge(s))==86
assert (s.part.value_counts()==pd.Series(dict(train=22,val=8,logit=8,cal=8,main=46,site=16,extra=16)).reindex(s.part.value_counts().index)).all()
all_outputs=[];qrows=[];recordings=[]
for subset,df in [('all',data),('near',data[data.L.between(0,1,inclusive='right')])]:
    # Separate conditional diagnostic for a predicted lower gap near the boundary.
    thresholds={}
    for name,x in df[df.part.eq('cal')].groupby('dataset'):
        n=len(x);k=(95*(n+1)+99)//100
        q=sorted(x.score)[k-1] if k<=n else np.inf
        thresholds[name]=q
        qrows.append((subset,name,n,k,q))
    z=df.assign(q=df.dataset.map(thresholds))
    def report(x):
        agg=dict(n=len(x),n_rec=x[['dataset','r']].drop_duplicates().shape[0])
        gt=x.truth<=0;agg['truth_contact']=int(gt.sum())
        for label,d in [('0',0),('q',x.q),('30',.30)]:
            miss=(x.score>d)
            alert=x.L<=d
            agg.update({'outside_'+label:int(miss.sum()),'coverage_'+label:float(1-miss.mean()),
                        'alerts_'+label:int(alert.sum()),'missed_contacts_'+label:int(((~alert) & gt).sum()),
                        'false_alerts_'+label:int((alert&~gt).sum())})
            assert ((~alert) & gt).sum()<=miss.sum()
        return agg
    for (part,ds,r),g in z.groupby(['part','dataset','r']):
        recordings.append(dict(subset=subset,part=part,dataset=ds,r=r,**report(g)))
    for part in parts+['test']:
        t=z[z.part.ne('cal') if part=='test' else z.part.eq(part)]
        for ds,g in list(t.groupby('dataset'))+[('all',t)]:
            all_outputs.append(dict(subset=subset,part=part,dataset=ds,**report(g)))
q=pd.DataFrame(qrows,columns=['subset','dataset','n','rank','q'])
summary=pd.DataFrame(all_outputs)
for name,v in [('thresholds',q),('coverage',summary),('byrecording',pd.DataFrame(recordings))]:
    v.to_csv(D/(name+'.csv'),index=False)
print(q.to_string(index=False))
print(summary[(summary.dataset=='all')|(summary.part=='test')].round(5).to_string(index=False))
