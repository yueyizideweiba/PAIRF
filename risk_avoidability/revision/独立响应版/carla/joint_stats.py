"""Paired state/decision propagation after adding interaction hypotheses."""
import json,gzip
import numpy as np
from pathlib import Path
from check import save
def row(folder,mode):
    a=json.load(gzip.open(folder/(mode+'.json.gz')))
    b=json.load(gzip.open(folder/'111ego.json.gz'))
    first=a['log'][0]['frame'];prev=b['log'][0]['frame']
    stop=min([z[0]-first for z in a['collisions']]+[z[0]-prev for z in b['collisions']]+[len(a['log'])-1])
    zs=[q for q in a['log'][:stop+1] if q['info']]
    hints=[q for q in zs if 'look' in q['info']]
    affected=[q for q in hints if q['info']['look_active']]
    changed=[q for q in affected if q['info']['r']!=q['info']['k']]
    separate=[q for q in affected if np.max(np.array(q['info']['lookC'])+np.array(q['info']['lookP'])-q['info']['lookD'])>1e-8]
    distinct=[q for q in affected if np.ptp(np.array(q['info']['lookP'])[q['info']['look_ok']])>1e-8]
    state=' '.join(str(q['step']/20) for q in changed)
    def traj(z):return np.array([t['xyz'] for t in z['log'][:stop+1]])
    delta=np.max(np.linalg.norm((traj(a)-traj(b))[:,:,:2],axis=-1),axis=0)
    return dict(scene=folder.name,mode=mode,ticks=len(zs),motion_options=len(hints),active=len(affected),positive_increment=len(distinct),separate_peaks=len(separate),changes=len(changed),times=state,ego_max_change=round(delta[0],5),B_max_change=round(delta[4],5),C_max_change=round(delta[5],5),contact=int(bool(a['collisions'])),through=int(not a['collisions'] and a['log'][-1]['pos'][0]>=40))
if __name__=='__main__':
    rows=[row(d,m) for d in sorted(Path('joint').glob('*')) for m in ('111ego','111noP','111direct','111full')]
    save('joint_stats.csv',rows)
    for mode in ('111ego','111noP','111direct','111full'):
        print(mode,{k:sum(x[k] for x in rows if x['mode']==mode) for k in ['ticks','motion_options','active','positive_increment','separate_peaks','changes','contact','through']})
