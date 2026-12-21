"""All differences below are paired by initial condition. Unadjusted exact tests."""
from stats27 import *
variants={'hold':'constant','ref':'ego','direct':'mean','drop':'common_only','tail':'upper_increment','worst':'mean_guard','pair':'strict_mean','raw':'contact_mean','diff':'strict_tail','soft':'contact_tail'}
def merge():
 files=['strict','repeat2','stress','blind2']
 data=[];counter={}
 for t in files:
  df=read(t)
  ids=['kind','seed','case']
  if t=='strict':
   q=read('swept')
   df=pd.concat([df,q[q['mode']=='drop']])
  assert set(df['mode'])==set(variants)-({'drop'} if t=='stress' else set())
  n=1152 if t=='blind2' else 576
  assert len(df)==8*n*df['mode'].nunique() and df.groupby(['kind','mode']).size().eq(n).all()
  if t in ('strict','repeat2'):
    a=read('swept' if t=='strict' else 'reserve')
    for name in ['hold','ref','tail','direct','drop']:
     pd.testing.assert_frame_equal(a[a['mode']==name].set_index(ids).sort_index(),df[df['mode']==name].set_index(ids).sort_index())
  counter[t]=set(df[ids].itertuples(index=False,name=None))
  df['variant']=df['mode'].map(variants)
  df['cohort']=t;data.append(df)
 for j,k in enumerate(files):
  for l in files[:j]:assert not (counter[k]&counter[l])
 z=pd.concat(data)
 s=[]
 for tag,df in [('dev',z[z.cohort.isin(files[:2])]),('test',z[z.cohort.isin(files[2:])]),*z.groupby('cohort')]:
  for grp,d in [('all',df),*df.groupby('group')]:
   methods={k:v.set_index(ids).sort_index() for k,v in d.groupby('variant')}
   for m,v in methods.items():
    for b in ['ego','mean','mean_guard','common_only','upper_increment','strict_mean','strict_tail']:
     if b not in methods or (tag=='test' and ('common_only' in [m,b])): continue
     r=methods[b]; assert r.index.equals(v.index)
     same=v.ego&r.ego
     q=dict(cohort=tag,group=grp,variant=m,reference=b,n=len(v),clear=int((~methods['constant'].hit).sum()),hit=v.hit.sum(),ego=v.ego.sum(),new=v.new.sum(),bg=v.bg.sum(),finish=v.success.sum(),changed=v.override.sum(),ego_timing=((v.stop!=r.stop)&same).sum(),ego_partner=((v[['front','other','rear']]!=r[['front','other','rear']]).any(axis=1)&same).sum())
     for x in ['hit','ego','new','bg']:
      plus=int((v[x]&~r[x]).sum());minus=int((~v[x]&r[x]).sum())
      q.update({x+'_gone':minus,x+'_added':plus,x+'_p':binomtest(plus,plus+minus).pvalue if plus+minus else 1.})
     s.append(q)
 res=pd.DataFrame(s)
 res.to_csv(base/'guards.csv',index=False,float_format='%.9g')
 z.loc[(z.variant=='strict_mean')&(z.cohort.isin(files[2:]))].to_csv(base/'confirm_cases.csv.gz',index=False)
 print(res.query('group=="all" and reference=="ego" and cohort in ["dev","test"]').iloc[:,:21].to_string(index=False))
if __name__=='__main__':merge()
