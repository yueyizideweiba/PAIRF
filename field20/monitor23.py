from pathlib import Path
import pandas as pd,json,gzip,sys
d=Path('study/x21pub'); records=[]
for field in ('idm','ppo','smart'):
 a=pd.read_csv(d/('smarttraffic.csv' if field=='smart' else 'episodes.csv'))
 if 'bg' in a:a=a[a.bg.eq(field)]
 matched=a[a.method.eq('matched')].set_index('j')
 seen=[]
 for p in sorted(d.glob('compare23_'+field+'_*.jsonl.gz')):
    for line in gzip.open(p,'rt'):
        j,bg,v=json.loads(line);assert bg==field
        if 'hit' not in v['matched']:continue
        k=v['matched'];seen.append(j)
        assert j in matched.index
        for key in ['hit','goal','road','steps']:assert k[key]==matched.at[j,key],(j,key)
        for m in ['matched','active','mean']:
            q=v[m]; sw=int('identical' not in q and m!='matched')
            records.append([field,j,m,q['hit'],q['road'],q['goal'],len(q['events']),sw,int(q['events']!=k['events']),int(k['hit']!=q['hit'])])
 if '--partial' not in sys.argv:assert len(seen)==len(set(seen))==len(matched)
r=pd.DataFrame(records,columns='background j method hit road goal pairs new_selection pair_diff hit_diff'.split())
print(r.groupby(['background','method']).agg(n=('j','size'),**{k:(k,'sum') for k in r.columns[3:]}).to_string())
if '--partial' not in sys.argv:r.to_csv(d/'sensitivity23.csv',index=False)
