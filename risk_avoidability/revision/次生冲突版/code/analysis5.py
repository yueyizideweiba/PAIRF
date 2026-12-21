from pathlib import Path
import pandas as pd, numpy as np, json,sys
from scipy.stats import binomtest
root=Path(__file__).resolve().parent/'study'
def dif(a,b):
 a,b=np.asarray(a,bool),np.asarray(b,bool)
 x=int((a&~b).sum());y=int((~a&b).sum());n=len(a)
 z=np.random.default_rng(657).multinomial(n,[x/n,y/n,1-(x+y)/n],20000)
 return [x,y,(y-x)*100/n,*np.quantile(100.*(z[:,1]-z[:,0])/n,[.025,.975]),binomtest(x,x+y,.5).pvalue if x+y else 1.]
def get(label,kind,pol):
 if label=='primary' and (pol=='brake' or pol=='old'):
  pol='pair' if pol=='old' else pol
  if kind=='resume':return pd.read_csv(root/'return4.csv').query('policy==@pol').reset_index(drop=True).assign(kind=kind)
  d=root/'assist4';pat=f'966*_{kind}_1024_{pol}.csv'
 else:d=root/'runs5';pat=f'{label}_{kind}_*_1024_{pol}.csv'
 paths=list(d.glob(pat));assert len(paths)==1,(label,kind,pol)
 return pd.read_csv(paths[0])
sets={'common':('primary',['merge','cross','abort','cutbrake']),'repeat':('primary',['resume']),'all5':('primary',['merge','cross','abort','cutbrake','resume']),'first':('fresh',['hesitate','yieldlate']),'second':('blind',['timid','signal'])}
def summary():
 rows=[];comp=[]
 for name,(label,kinds) in sets.items():
  if label=='blind' and not list((root/'runs5').glob('blind*signal*brake*')):continue
  policies=['brake','pair','node','sum','guardraw','guard','guardinc','guardplain','wideguard']+([] if label=='blind' else ['sumnoinc','sumunpaired','widesum'])
  for sub in [kinds]+([[i] for i in kinds] if len(kinds)>1 and name!='all5' else []):
   key=name if sub==kinds else sub[0]
   allp={p:pd.concat([get(label,k,p) for k in sub],ignore_index=True) for p in policies}
   if label=='primary':
    for k in sub:
     x=get(label,k,'old');y=get(label,k,'pair')
     assert np.array_equal(x[['case','hit','ego','bg','stop']],y[['case','hit','ego','bg','stop']]),k
   for p,a in allp.items():
    assert (a.hit==(a.ego|a.bg)).all() and len(a)==1024*len(sub) and (a.case.values==np.tile(np.arange(1024),len(sub))).all()
    rows.append([key,p,len(a),a.hit.sum(),a.ego.sum(),a.bg.sum(),a.success.sum(),a.rear_brake.mean(),a.progress.mean(),a.effort.mean(),(a.changed>0).sum() if 'changed'in a else 0])
    for z in ['guard','sum','node']:
     b=allp[z]
     for m in ['hit','ego','bg','success']:
      comp.append([key,p,z,m,*dif(a[m],b[m]),(a.bg&~b.hit).sum(),(a.bg&b.ego).sum(),(~a.hit&b.bg).sum(),(a.ego&b.bg).sum(),(~a.hit&b.ego).sum(),(a.ego&~b.hit).sum()])
 df=pd.DataFrame(rows,columns='test method n hit ego bg success rear progress effort changed'.split())
 df.to_csv(root/'aggregate5.csv',index=False)
 ds=pd.DataFrame(comp,columns='test a b item cleared added pp lo hi p bs be sb eb se es'.split())
 ds.to_csv(root/'effects5.csv',index=False)
 print(df[df.test.isin(['all5','first','second'])].round(3).to_string(index=False))
 print(ds[(ds.a=='node')&(ds.b=='guard')&(ds.item=='hit')].round(3).to_string(index=False))
def public(src,bg,n):
 methods=['smart','hybrid','ppo','pdm','conditioned_normal','response','node','graph']
 q=pd.DataFrame([json.loads((src/f'{i}_{p}_{bg}.json').read_text()) for i in range(352,352+n) for p in methods])
 assert q.scenario.nunique()==n and (q.groupby('j').scenario.nunique()==1).all()
 assert (q.hit.notna().groupby(q.j).sum().isin([0,len(methods)])).all()
 (root/f'public5_{bg}.json').write_text(json.dumps(q.fillna('-').to_dict('records')))
 q=q.dropna(subset=['hit']).copy()
 q['nchg']=q.changed.gt(0);q['nsec']=q.delta.gt(0);q['count']=q.events.map(len)
 s=q.groupby('method').agg(n=('j','size'),hit=('hit','sum'),road=('road','sum'),goal=('goal','sum'),comp=('comp','mean'),changed=('nchg','sum'),sec=('nsec','sum'),pairs=('count','sum'))
 print(s)
 s.to_csv(root/f'tally5_{bg}.csv')
 rows=[]
 b=q[q.method=='graph'].set_index('j')
 for p in methods:
  a=q[q.method==p].set_index('j');assert (a.scenario==b.scenario).all()
  for j in a.index:
   t=min(a.steps[j],b.steps[j]);u,v=[{x for x,y in w.events[j].items() if y<=t} for w in (a,b)]
   rows.append([j,p,t,len(u-v),len(v-u),len(u&v),a.hit[j],b.hit[j],a.goal[j],b.goal[j]])
 d=pd.DataFrame(rows,columns='j method t eliminated new shared a_hit b_hit a_goal b_goal'.split());d.to_csv(root/f'edges5_{bg}.csv',index=False)
 print(d.groupby('method')[['eliminated','new','shared']].sum())
if __name__=='__main__':
 if len(sys.argv)>1: public(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
 else:summary()
