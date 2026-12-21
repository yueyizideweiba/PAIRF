"""Figure 10. Read only the two result traces. Save the case-level measurements."""
from pathlib import Path
import os,json
from clear4 import episode
import pandas as pd
import numpy as np
u=Path(os.environ['U'])
rows=[]
for name in ['field','joint']:
    a,k,g,info=episode(59,name,u/'trace')
    r=json.loads((u/'log'/('59_'+name+'_idm.json')).read_text())
    assert r['scenario']=='342223a964b49629' and r['goal']==1
    assert np.flatnonzero(info[:,1]!=info[:,2])[0]==11
    assert a[32,k,8]==709 and a[32,0,8]==567
    rows.append([r['scenario'],name,1.1,info[11,7],info[11,8],info[11,5+(name=='joint')],3.2,g[32,0],np.min(g),r['steps']*.1])
out=pd.DataFrame(rows,columns='scenario method rerank_s speed_target offset paired_weight observation_s gap_at_observation min_gap_recorded goal_s'.split())
assert np.allclose(out.gap_at_observation,[1.34,4.17],atol=.005)
assert np.allclose(out.paired_weight,[.050,.010],atol=.0005)
assert np.allclose(out.speed_target,[15,5])
out.to_csv(Path(__file__).parent/'study'/'public59_summary.csv',index=False)
