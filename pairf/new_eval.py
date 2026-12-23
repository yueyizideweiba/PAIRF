from checkstats import *
import variant_eval as v,inspect
def run_extra():
 src=inspect.getsource(v.compare).replace('variant_', 'restricted_').replace("'preview'","'restricted'")
 tmp=dict(globals());exec(src,tmp)
 tmp['compare']('close',w/'close',w/'revisedclose')
def pair_fresh():
 cache={};rows=[];pairs=[]
 for n,spec in json.loads((w/'fresh.json').read_text()).items():
  b,s=n.split('_');key=dict(batch=b,scene=s,family=a.family(s))
  x=a.episode(w/'freshonly'/n/'only_primary.json.gz',spec,'only_primary',key,cache)
  y=a.episode(w/'fresh'/n/'lean.json.gz',spec,'lean',key,cache)
  for e in [x,y]:
   extra(*e);rows.append(e[0])
  pairs.append(a.difference(key,x,y))
 q=pd.DataFrame(rows);p=pd.DataFrame(pairs)
 q.to_csv(w/'audit/fresh_only.csv',index=False);p.to_csv(w/'audit/fresh_only_pairs.csv',index=False)
 print(a.totals(q,['method']).to_string(index=False));print(a.totals(q,['family','method']).to_string(index=False))
 print(p.groupby(['removed_pairs','added_pairs']).size())
 d=pd.read_csv(w/'audit/cases.csv',keep_default_na=False).query("batch!='third' and method in ('only_primary','lean')")
 f=pd.concat([d.assign(scope='first96'),q.assign(scope='fresh96')])
 t=pd.DataFrame(a.paired(f));t.to_csv(w/'audit/paired_only.csv',index=False)
 print(t[t.metric.isin(['ego','contact','done'])].to_string(index=False))
if __name__=='__main__':
 if 'close' in sys.argv:run_extra()
 if 'fresh' in sys.argv:pair_fresh()
