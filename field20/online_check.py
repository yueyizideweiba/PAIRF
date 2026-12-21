"""Cross-check on one observed instant in every main or held recording."""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from maneuver import out, tmp, surface, recorded
from triad_query import evaluate
from recheck import vet,fix,work,site

def check():
    records=[]
    for base in (tmp,site):
        for f in sorted(base.glob('*_*')):
            ds,r,rows=pickle.loads(f.read_bytes())
            d=pd.read_csv(work/(f.name+'.csv.gz'))
            v=d.query('action==0').sort_values(['road','w'],ascending=False).iloc[0]
            rows=[row for row in rows if row[0]==v.e and row[1]['frame']==v.f]
            missing,_=vet(ds,r,rows)
            (e,row,pairs),=rows
            # Input contains the forecast tuple and current states only.
            now={k[1].track_id:fix(k[1],missing) for k in pairs}
            forecast={k[1].track_id:k[2] for k in pairs}
            res=evaluate(pairs[0][0],now,forecast,surface(ds,r))
            ref=d[(d.e==e)&(d.f==row['frame'])].sort_values('action')
            np.testing.assert_array_equal(ref.road,res['road'])
            for a,b in [('w','worst'),('h','max_transfer'),('g','net')]:
                np.testing.assert_allclose(ref[a],res[b],atol=1e-5)
            records.append([ds,r,e,v.f,res['phase'],res['action'],np.max(abs(ref.w.values-res['worst']))])
    assert len(records)==62
    d=pd.DataFrame(records,columns='ds r e f phase action max_abs_error'.split())
    d.to_csv(out/'online_audited.csv',index=False)
    print(len(d),d.max_abs_error.max())
if __name__=='__main__':check()
