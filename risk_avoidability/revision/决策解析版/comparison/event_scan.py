"""Count physical events directly, independent of polygon and map checks."""
import gzip,json,os
from pathlib import Path
from collections import Counter
import pandas as pd
from scipy.stats import binomtest
def scan(folder):
    rows=[]
    for f in sorted(Path(folder).glob('*/*.json.gz')):
        with gzip.open(f) as stream:d=json.load(stream)
        a=d['log']
        assert len(a)==136 and a[-1]['frame']-a[0]['frame']==135
        t=Counter(''.join(sorted(x[1:3])) for x in d['collisions'])
        scene=f.parent.name
        collision=bool(t)
        delta=[z['pos'][0]-a[0]['pos'][0] for z in a]
        pre=next(iter(d['collisions']),[a[-1]['frame']+1])[0]-a[0]['frame']
        peak=max([0.]+[(z['v'][0]-y['v'][0])/.5 for z,y in zip(a[:pre],a[10:pre])])
        rows.append(dict(scene=scene,family=scene.rstrip('0123456789'),mode=d['mode'],contact=collision,
            ex='EX' in t,ey='EY' in t,ego=any('E' in p for p in t),
            neighbor=any(len(p)==2 and 'E' not in p for p in t),new_target=any(len(p)==2 and 'E' in p and p!='EX' for p in t),
            done=not collision and max(delta)>=45,strong_brake=peak>=4,dist=delta[-1],pairs='|'.join(sorted(t))))
    df=pd.DataFrame(rows)
    print(df.groupby('mode').agg(n=('scene','size'),**{k:(k,'sum') for k in ('contact','ego','neighbor','ex','ey','new_target','done','strong_brake')}))
    for col in ('contact','done'):
        for key,g in df.groupby('mode'):
            a=g.set_index('scene')[col]
            b=df[df['mode']=='full'].set_index('scene')[col]
            a,b=a.align(b,join='inner')
            x,y=(a&~b).sum(),(b&~a).sum()
            if x+y:print(key,col,x,y,binomtest(x,x+y).pvalue)
    assert len(df)==160 and not df.duplicated(['scene','mode']).any()
    if len(df)==160:
        s=pd.read_csv(Path(os.getenv('REPORT','.'))/'test_records.csv')
        t=df.merge(s,on=['scene','mode'],suffixes=['','_ref'])
        assert len(t)==160
        for col in ('ex','ey','contact','done','ego','neighbor','strong_brake'):
            assert (t[col]==t[col+'_ref']).all()
        print('Independent checks passed.')
if __name__=='__main__':scan(Path(os.getenv('RESULTS','.'))/'test')
