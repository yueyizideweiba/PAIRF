"""Stress test with the 64 closest constant-velocity approaches at frame zero and SMART as traffic."""
from pathlib import Path
import pandas as pd, json, sys,os
D=Path(__file__).parent/'study/x17'
def ids():
    return list(pd.concat(pd.read_csv(p) for p in D.glob('screen_*.csv')).query('included').sort_values(['distance','j']).head(64).j)
def run(i,n):
    from fast5 import setup
    setup()
    import audit9
    sys.modules['pairs5']=audit9
    import smart5, rated17
    rated17.newenv=smart5.newenv
    for j in ids()[i::n]:
        cached={}
        p=D/f'traffic_{j}.json'
        if p.exists():continue
        for m in ['hybrid','pdm','ppo','paired','remove','ego','bypass']:
            r=cached.get(m)
            if r is None:
                r=(smart5 if m in ['hybrid','pdm','ppo'] else rated17).trial(j,m,'smart')
                cached[m]=r
                for k,v in r.get('reuse',{}).items():
                    if k not in cached:cached[k]=dict(r,method=k,identical=m,**v)
            if 'hit' not in r:break
            print(j,m,r['hit'],r['goal'],flush=True)
        p.write_text(json.dumps(cached))
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
