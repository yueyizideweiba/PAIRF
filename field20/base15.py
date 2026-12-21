"""Execute planner and traffic independently through the same environment interface."""
import sys,pandas as pd,json
from pathlib import Path
from fast5 import setup
setup()
import audit9; sys.modules['pairs5']=audit9
if __name__=='__main__':
    start,stride,first,bg=sys.argv[1:5]
    src=Path(__file__).resolve().parent/'study/x15'
    indices=pd.read_csv(src/f'screen_{first}.csv').query('included').j.tolist()
    for j in indices[int(start)::int(stride)]:
        assert Path(f'maps/validation/map_{j:06d}.bin').stat().st_size>0
        for method in sys.argv[5:]:
            f=Path(f'log15/{j}_{method}_{bg}.json')
            if f.exists():continue
            if method=='smart':from smart5 import trial
            elif method in ['full','direct9','removed']:from drive9 import trial
            else:from public_policy15 import trial
            row=trial(j,'graph' if method=='legacy' else method,bg)
            print(j,method,row.get('hit'),row.get('goal'),flush=True)
            f.with_suffix('.tmp').write_text(json.dumps(row))
            f.with_suffix('.tmp').rename(f)
