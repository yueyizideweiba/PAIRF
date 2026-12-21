"""Table 6. Use only the corrected planning branches and the original author implementations."""
import pandas as pd
from pathlib import Path
from auditbench17 import bench,D
def main():
    original=pd.concat((pd.read_csv(D/'public.csv'),pd.read_csv(D/'public_smart.csv').assign(bg='smart')))
    original=original[original.method.isin(bench)]
    new=pd.read_csv(D/'public18.csv')
    cols='j method bg hit road goal'.split()
    x=pd.concat([original[cols],new[cols]])
    assert not x.duplicated(['j','method','bg']).any()
    for bg,frame in x.groupby('bg'):
        z=frame[frame.method=='hybrid'].set_index('j').sort_index()
        assert len(z)==(64 if bg=='smart' else 305)
        for meth,series in frame.groupby('method'):
            y=series.set_index('j').sort_index()
            assert y.index.equals(z.index)
            if meth=='bypass':
                assert (z[['hit','road','goal']]==y[['hit','road','goal']]).all().all()
    summary=x.groupby(['bg','method']).agg(n=('j','size'),contacts=('hit','sum'),offroad=('road','sum'),reached=('goal','sum'))
    summary.to_csv(D/'baselines19.csv')
if __name__=='__main__':main()
