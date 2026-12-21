from analysis5 import *
def tabulate():
 # Two experiments with the same 2048 initial conditions: do not pool as iid samples.
 rows=[]
 for tag,kinds in [('gap',['alert','accept']),('primary',['cross','resume']),('fresh',['hesitate','yieldlate']),('blind',['timid','signal']),('mutual',['resume','hesitate','yieldlate','timid','signal'])]:
  for kind in kinds:
   def read(p):
    q=list((root/'runs5').glob(f'{tag}_{kind}_*_{p}.csv'));assert len(q)==1
    return pd.read_csv(q[0])
   a=read('node')
   for p in (['node','guard','paired8']+(['guardraw','pair'] if tag=='gap' else ['netdiff'])):
    b=read(p);assert b.case.equals(a.case) and b.kind.equals(a.kind)
    assert ((b.bg|b.ego)==b.hit).all()
    rows.append([tag,kind,p,len(a),int(b.hit.sum()),int(b.ego.sum()),int(b.bg.sum()),int(b.success.sum()),b.rear_brake.mean(),*dif(a.hit,b.hit),*dif(a.bg,b.bg)[:2]])
 t=pd.DataFrame(rows,columns='set kind method n total ego bg success rear resolved new pp lo hi p cleared_bg added_bg'.split())
 t.to_csv(root/'sensitivity8.csv',index=False);print(t[t.set=='gap'].round(4).to_string(index=False))
 for bg in ['idm','ppo']:
    d=pd.DataFrame(json.loads((root/f'public5_{bg}.json').read_text()))
    d=d[d.n!='-'].copy()
    assert d.groupby('j').v0.nunique().max()==1
    x=d[d.v0>2].copy()
    for k in ('hit','road','goal','delta','changed'):x[k]=x[k].astype(int)
    x.groupby('method').agg(n=('j','size'),hit=('hit','sum'),road=('road','sum'),goal=('goal','sum'),delta=('delta','sum'),changed=('changed','sum')).to_csv(root/f'moving8_{bg}.csv')
if __name__=='__main__':tabulate()
