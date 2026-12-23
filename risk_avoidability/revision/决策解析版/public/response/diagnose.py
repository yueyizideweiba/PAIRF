"""Verify exploratory intervention tables and numerical action reversals."""
from pathlib import Path
import pandas as pd, numpy as np, json, gzip, os
r=Path(__file__).resolve().parent
out=Path(os.environ.get('RESULTS_OUT',str(r)))
a=pd.DataFrame(json.load(gzip.open(r/'actuator.json.gz')))
ep=pd.read_csv(r/'episodes.csv')
assert len(a)==156
u=a[a['limit']==0].sort_values(['j','bg']).reset_index(drop=True)
v=ep[ep.method=='nominal'].sort_values(['j','bg']).reset_index(drop=True)
for name in ['steps','hit','road','goal','npairs','continued']:
 assert (u[name]==v[name]).all()
for x in a.itertuples():
 c=np.array(x.commands)
 assert len(c)==x.steps
 assert np.isclose(c[:,4],np.diff(np.r_[0.,c[:,2]])).all()
 assert x.continued==len(x.events)
assert a[a['limit']==1].steer_jump.sum()==0
s=a.groupby(['limit','bg'])[['goal','road','hit','npairs','continued','steer_jump','lat_excess','changes']].sum()
s.to_csv(out/'actuator.csv')
print(s.to_string())
p=pd.read_csv(r/'pulses.csv')
assert len(p)==111 and p.target.min()>0
print(p.groupby('j').agg(probes=('target','size'),first=('target','min'),last=('target','max'),ego_hit=('hit','sum'),goal=('goal','sum')))
z=json.load(gzip.open(r/'result.json.gz'))
prec={(x['j'],x['bg'],x['t']):x for x in json.load(open(r/'precision.json'))}
contrast=[]
for name,c in z.items():
 if '_matched_' not in name:continue
 a=c['pairwise']
 for t,x in enumerate(a['log']):
  w=prec.get((a['j'],a['bg'],t),x)
  j,d=map(x['options'].get,['pairwise','drop'])
  if j==d:continue
  assert w['options']==x['options']
  def cost(i):
   b,p,_,s=w['I'][str(i)]
   return b+p+s
  contrast.append(dict(j=a['j'],bg=a['bg'],step=t,drop=d,full=j,score_gain=cost(d)-cost(j),command=int('drop' in x['other']),precise=int(w is not x)))
q=pd.DataFrame(contrast).sort_values(['j','bg','step'])
assert len(q)==3 and q.command.sum()==2 and (q[q.command==1].precise==1).all()
q.to_csv(out/'margins.csv',index=False)
print(q.to_string(index=False))
print('diagnostic checks passed')
