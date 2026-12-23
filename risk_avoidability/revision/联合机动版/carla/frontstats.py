from pathlib import Path
import gzip,json
import numpy as np
import pandas as pd

def load(f):
    z=json.load(gzip.open(f));x=np.array([t['xyz'] for t in z['log']]);pre=z['log'][0]['frame']
    if z['collisions']:
        first=z['collisions'][0]
        return x,(''.join(sorted(first[1:3])),(first[0]-pre)/20.)
    return x,('',None)

processed=[]
for stage,prev in [('study','previous'),('confirm','after'),('diagnostic','diagnostic')]:
    for file in sorted(Path('efficient_'+stage).glob('*/full.json.gz')):
        case=file.parent.name
        ref,h=load(file)
        row=dict(source=stage,scene=case,pareto=h[0],time=h[1])
        for method in ('gated','full','reduced'):
            x,k=load(Path(prev)/case/(method+'.json.gz'));assert np.array_equal(ref[0],x[0])
            row[method]=k[0];row['same_'+method]=int(np.array_equal(x,ref))
        processed.append(row)
df=pd.DataFrame(processed);df.to_csv('frontier.csv',index=False)
print(df.groupby('source')[['same_gated','same_full','same_reduced']].sum())
for col in ['pareto','gated','full','reduced']:print(col,(df[col]!='').sum())
