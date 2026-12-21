"""Same-initial-state exploratory retention check."""
from pathlib import Path
from analysis5 import dif
from report15 import C
import numpy as np,pandas as pd
V=Path(__file__).parent
D=V/'study/x15'
def review():
    rows=[];paired=[]
    for lab,kind,n in [('primary','resume',1024),('final','restart',768),('test15','restart',3072),('balance','resume',1536),('balance','restart',1536)]:
        stats={}
        for key,pol in [('hold','hold'),('off',C+'zero'),('full',C),('retain',C+'retain')]:
            folder=V/'study/new' if key=='hold' and lab in ['primary','final'] else D
            sources=sorted(folder.glob(f'{lab}_{kind}_*_*_{pol}.csv'))
            a=[]
            for p in sources:
                sd,size=map(int,p.name.split('_')[2:4])
                x=pd.read_csv(p).assign(seed=sd)
                assert (x.case.to_numpy()==np.arange(size)).all() and (x.policy==pol).all() and (x.kind==kind).all()
                assert np.array_equal(x.hit,x.ego|x.bg)
                a.append(x)
            t=pd.concat(a,ignore_index=True)
            idx=t[['seed','case']]
            assert not idx.duplicated().any() and len(t)==n
            if key=='hold':clean=t.hit.eq(0);original=idx
            else:assert idx.equals(original)
            stats[key]={'hit':t.hit,'ego':t.ego,'bg':t.bg,'induced':t.bg[clean],'success':t.success}
            rows.append([lab,kind,key,n,clean.sum(),*(v.sum() for v in stats[key].values())])
        for ref in ['off','full']:
            for metric,var in stats['retain'].items():
                paired.append([lab,kind,ref,metric,len(var),*dif(stats[ref][metric],var)])
    out=pd.DataFrame(rows,columns='group type policy n clean hit ego bg induced success'.split())
    out.to_csv(D/'retain16.csv',index=False)
    pd.DataFrame(paired,columns='group type ref metric n removed added pp low high p'.split()).to_csv(D/'contrasts16.csv',index=False)
    return out
if __name__=='__main__':print(review().to_string(index=False))
