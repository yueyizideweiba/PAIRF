from report4 import *
u=pd.concat([pd.read_csv(p) for p in sorted((out/'assist4').glob('966*.csv'))])
assert len(u)==4096*6
print(u.groupby('policy').agg(dict(hit='sum',ego='sum',rear='sum',bg='sum',success='sum',effort='mean',progress='mean',rear_brake='mean',strong='mean')).round(4).to_string())
print(u.pivot_table(index='kind',columns='policy',values='hit',aggfunc='sum'))
def boot(d):
 rng=np.random.default_rng(4242)
 return np.round(np.quantile(np.concatenate([d[rng.integers(0,len(d),(100,len(d)))].mean(1) for i in range(50)]),[.025,.975]),5)
res=[]
for sub,d in [('all',u),('new',u[u.kind.isin(['abort','cutbrake'])]),('high',u[u.case%2==1])]:
 for ref,new in [('oldpair','pair'),('brake','pair'),('nopair','pair'),('pair','assist'),('nopair','assist')]:
  a,b=[d[d.policy==k].set_index(['kind','case']).sort_index() for k in [ref,new]]
  assert a.index.equals(b.index)
  row=[sub,ref,new,len(a),a.hit.sum(),b.hit.sum(),*paired(a.hit,b.hit)]
  for key in ['hit','rear_brake','strong','progress']:
   v=b[key].astype(float)-a[key].astype(float)
   row.extend([v.mean(),*boot(v.values)])
  q=(~a.hit)&(~b.hit)
  v=(b.rear_brake-a.rear_brake)[q]
  row.extend([q.sum(),v.mean(),*boot(v.values)])
  res.append(row)
z=pd.DataFrame(res,columns='subset ref new n a b gain loss p dh hlow hhi dbr brlow brhi ds slow shi dprog plow phi both dbrboth blo bhi'.split())
z.to_csv(out/'confirm_stats4.csv',index=False)
print(z.iloc[:4].round(4).to_string(index=False))
