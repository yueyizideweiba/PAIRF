"""Rebuild the feature split in a temporary folder, without reusing old cache entries."""
import prepare, tempfile
from pathlib import Path
import numpy as np,pandas as pd
def check():
    original=prepare.CACHE
    rows=[]
    with tempfile.TemporaryDirectory() as d:
        try:
            prepare.CACHE=Path(d)
            for r in [*range(16),*range(20,24)]:
                for i,ds in enumerate(prepare.DOM):
                    if (i,r)==(2,10): continue
                    prepare.build((i,r))
                    p=f'{i}_{r:02}.npz'
                    with np.load(original/p) as a,np.load(prepare.CACHE/p) as b:
                        assert set(b.files)-set(a.files) <= {'baseline'} and set(a.files)<=set(b.files)
                        changed=[k for k in a.files if not np.array_equal(a[k],b[k])]
                        rows.append((ds,r,int(a['ids'][0,2]),len(a['ids']),','.join(changed)))
        finally:prepare.CACHE=original
    df=pd.DataFrame(rows,columns='ds logical file n different_arrays'.split())
    df.to_csv(Path(__file__).parent/'study/recheck.csv',index=False)
    assert not df.duplicated(['ds','file']).any() and not (df.different_arrays!='').any()
    print(len(df),df.n.sum(),'identical')
if __name__=='__main__':check()
