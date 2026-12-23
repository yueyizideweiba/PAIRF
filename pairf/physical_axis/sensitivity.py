"""Sensitivity of the complete action set, using the enhanced predictor."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'physics'))
import replay_physics as rp
from plot_physics import plot
def read_scores(path,speeds):
    a=pd.read_csv(D.parent/'predict/replay_axis37.csv.gz')
    b=pd.read_csv(speeds)
    assert (a.action.values.reshape(-1,20)==np.arange(20)).all()
    np.testing.assert_allclose(a.speed.values[::20],b.speed.values,atol=1e-6)
    one=a.iloc[::20]
    np.testing.assert_array_equal(one.ds+'_'+one.r.astype(str),b.recording)
    np.testing.assert_array_equal(np.where(one.group=='extra','extra','main'),b.part)
    for g in ['primary','site','extra']:
        keep=(a.group.values[::20]==g)&a.road.values[::20]
        values={k:a[k].values.reshape(-1,20)[keep] for k in ['road','hit','new','w','wp','h','hp']}
        yield g,b[keep].reset_index(drop=True),values
if __name__=='__main__':
    rp.run(D,D.parent/'physics/initial_speed.csv.gz',D,loader=read_scores)
    plot(D,D)
