from itertools import product
from pathlib import Path
import sys,json,os
sys.path.insert(0,os.environ['ROOT']+'/closed')
from make import case
import numpy as np
rng=np.random.default_rng(230703)
# 2 x 2 x 2 x 2 x 3, all within the original Town05 lead-braking ranges.
grid={}
for t,(v,h,y,f,law) in enumerate(product([13.3,14.3],[6.55,6.90],[20.0,23.0],[24.,26.5],['acc','safe','idm'])):
 z=case(v=v,h=h,y=y,f=f,vy=20.5,law=law)
 z['delay']=[0]+rng.integers(8,15,5).tolist()
 grid[f'weak{t:02d}']=z
Path('grid.json').write_text(json.dumps(grid,indent=2))
