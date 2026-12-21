import json
from traffic17 import ids,D
import pandas as pd
def check():
 rows=[]
 for j in ids():
    x=json.loads((D/f'traffic_{j}.json').read_text())
    if 'hit' not in x['hybrid']:continue
    assert all(x['hybrid'][key]==x['bypass'][key] for key in ('steps','hit','goal','events','road'))
    for m in ['hybrid','pdm','ppo','paired','remove','ego','bypass']:
        r=x[m];rows.append([j,m,r['hit'],r['road'],r['goal'],len(r['events']),int('remove' not in x['paired']['reuse'])])
 a=pd.DataFrame(rows,columns='j method hit road goal events switch'.split())
 a.to_csv(D/'public_smart.csv',index=False)
 print(a.groupby('method').agg(dict(j='size',hit='sum',road='sum',goal='sum',events='sum',switch='sum')))
if __name__=='__main__':check()
