from checkstats import *
out=w/'audit'
z=zipfile.Path(zipfile.ZipFile(root/'guard/logs.zip'));cache={}
trials=[];changes=[]
for batch in ['all','fresh','grid']:
 for n,spec in json.loads((w/(batch+'.json')).read_text()).items():
  if batch=='grid':b,s=batch,n
  else:b,s=n.split('_')
  if b=='third':continue
  k=dict(scope=batch,batch=b,scene=s,family=a.family(s) if b!='grid' else 'middle')
  pp=(z/b/s if batch=='all' else w/batch/n)/'lean.json.gz'
  x=a.episode(w/('same'+batch)/n/'only_primary.json.gz',spec,'only_primary',k,cache)
  y=a.episode(pp,spec,'lean',k,cache)
  x[0]['method']='one_responding'
  for e in (x,y):extra(*e);trials.append(e[0])
  pair=a.difference(k,x,y)
  if pair['first_step']!=None:
   s0=pair['first_step'];assert s0%5==0
   l=x[1][s0]['info'];r=y[1][s0]['info']
   assert all(l[key]==r[key] for key in ['actions','allowed','mask','cost','ref','by_pair','primary','score'])
   assert l['primary'] is not None
   np.testing.assert_allclose(l['objective'],np.array(l['by_pair'])[:,l['primary']],rtol=1e-14)
  changes.append(pair)
  if n=='weak47':
   q=read(w/'grid/weak47/only_primary.json.gz')
   assert all(r1['cmd']==r2['cmd'] and r1['steer']==r2['steer'] and r1['xyz']==r2['xyz'] for r1,r2 in zip(x[1][:59],q['log'][:59]))
   assert x[0]['pairs']=='EY' and x[0]['first_s']==2.95
q=pd.DataFrame(trials);r=pd.DataFrame(changes)
q.to_csv(out/'isolation.csv',index=False);r.to_csv(out/'isolation_pairs.csv',index=False)
summary=a.totals(q,['scope','method']);summary.to_csv(out/'isolation_totals.csv',index=False);print(summary.to_string(index=False))
print(a.totals(q,['scope','family','method'])[['scope','family','method','n','ego','neighbor','contact','done']].to_string(index=False))
print(r.groupby(['scope','removed_pairs','added_pairs']).size())
inf=pd.DataFrame(a.paired(q[q.scope!='grid']));inf.to_csv(out/'isolation_inference.csv',index=False)
print(inf[inf.metric.isin(['ego','contact','done'])].to_string(index=False))
