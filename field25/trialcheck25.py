from pathlib import Path
import numpy as np, pandas as pd,os,json
x=Path(__file__).resolve().parent
v=Path(os.environ['V'])/'study'
d=v/'x21'
def read(name,suffix):
 t=pd.concat([pd.read_csv(f).assign(seed=int(f.name.split('_')[2])) for f in sorted(d.glob(name+'_*_*_*_'+suffix+'.csv'))])
 return t.set_index(['kind','seed','case']).sort_index()
q=pd.concat([pd.read_csv(f) for f in (x/'results').glob('factor_*.csv.gz')])
assert len(q)==11520*8
for name in ['main','fresh']:
 h=read(name,'hold'); n=9984 if name=='main' else 11520
 assert len(h)==n and h.index.is_unique
 for mode,tag in [('solo','ref'),('bufferreserveplain','alldrop'),('bufferreserveraw','allraw'),('bufferreserve','all')]:
    tt=read(name,mode)
    assert tt.index.equals(h.index)
    print(name,mode,n,int(tt.hit.sum()),int(tt.ego.sum()),int(tt.bg.sum()),int((tt.bg&~h.hit).sum()),int(tt.success.sum()))
    if name=='fresh':
        copy=q[q['mode']==tag].set_index(h.index.names).sort_index()
        assert copy.index.equals(tt.index)
        cols=['stop','hit','ego','bg','front','rear','other','FR','FC','RC','success','steer']
        pd.testing.assert_frame_equal(copy[cols],tt[cols])
p=pd.DataFrame([json.loads(f.read_text()) for f in (v/'x17'/'paired').glob('*.json')])
assert len(p)==30
print(pd.DataFrame(p.best.tolist()).assign(variant=p.variant).groupby('variant')[['minADE','topADE','Q','coverage','missBCE']].mean().round(5))
print('paired source logs verified')
