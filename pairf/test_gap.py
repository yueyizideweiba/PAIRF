from pathlib import Path
import sys,os,numpy as np,json
sys.path.insert(0,os.environ['ROOT']+'/closed')
from make import case
# New starts with a nearby adjacent leader and a faster trailing car. Do not read outcomes.
rng=np.random.default_rng(811747);u=rng.uniform
target={}
for i in range(48):
 z=case(v=u(13.2,15.),h=u(6.5,8.25),y=u(18,31),f=u(18,21),vy=u(18.,22.),law=['acc','idm','safe'][i%3])
 z['delay']=[0]+rng.integers(8,15,5).tolist()
 target[f'close_middle{i}']=z
Path('close.json').write_text(json.dumps(target,indent=2))
