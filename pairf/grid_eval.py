from checkstats import *
cache={};results=[];diff=[]
for n,spec in json.loads((w/'grid.json').read_text()).items():
 key=dict(batch='grid',scene=n,family='middle')
 es={}
 for m in ['no_steer','only_primary','lean']:
  e=a.episode(w/'grid'/n/(m+'.json.gz'),spec,m,key,cache);extra(*e);results.append(e[0]);es[m]=e
 for m in ['no_steer','only_primary']:diff.append(a.difference(key,es[m],es['lean']))
q=pd.DataFrame(results)
q.to_csv(w/'audit/grid_cases.csv',index=False);pd.DataFrame(diff).to_csv(w/'audit/grid_matched.csv',index=False)
tot=a.totals(q,['method']);tot.to_csv(w/'audit/grid_totals.csv',index=False); print(tot.to_string(index=False))
s=q.pivot(index='scene',columns='method',values='pairs')
win=s[(s.no_steer=='EX')&(s.only_primary=='EY')&(s.lean=='')].index
print(q[q.scene.isin(win)&(q.method=='lean')][['scene','min_X','min_Y','ego_gap_pre','turn_dir','lat_max','offroad','offroad_max_m2','distance_m','Y_hard_s']].to_string(index=False))
print(s.value_counts())
