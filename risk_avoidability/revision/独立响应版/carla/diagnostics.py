import gzip,json,itertools
from pathlib import Path
import numpy as np
import pandas as pd
def load(p):return json.load(gzip.open(p))
def content(q):
    return np.array([t['xyz'] for t in q['log']])
rows=[]
for p in sorted(Path('raw').glob('*/111full.json.gz')):
    a=load(p)
    row={'case':p.parent.name}
    for mode in ['111ego','111noP','111direct']:
        b=load(p.parent/(mode+'.json.gz'))
        row[mode+'_state_diff']=float(np.abs(content(a)-content(b)).max())
    infos=[t['info'] for t in a['log'] if t['info']]
    row['active']=sum(t['active']>0 for t in infos)
    row['p_changes']=sum(t['r']!=t['k'] for t in infos)
    row['two_peaks']=sum(np.max(np.array(t['common'])+np.array(t['extra'])-np.array(t['direct']))>1e-8 for t in infos)
    row['active_actions']=sum(len([val for val,ok in zip(t['extra'],t['eligible']) if ok and val>0.]) for t in infos)
    row['throttle_time']=sum(t['cmd'][0]>0 for t in a['log'])/20.
    row['positive_positions']=a['log'][-1]['pos'][0]-a['log'][0]['pos'][0]
    x=Path('agents')/p.parent.name/p.name
    if x.exists():
        b=load(x)
        foreground=content(a)[:len(b['log'])]
        dims=min(len(b['log']),142 if b['collisions'] else 361)
        delta=np.array([t['v'] for t in a['log'][:dims]])-np.array([t['v'] for t in b['log'][:dims]])
        row['matched_n']=dims
        row['ego_v_delta']=abs(delta[:,0]).max()
        row['R_slow']=max(0.,-delta[:,1].min())
        row['T_slow']=max(0.,-delta[:,2].min())
        row['A_slow']=max(0.,-delta[:,3].min())
        row['removed_check_contact']=''.join(b['collisions'][0][1:3]) if b['collisions'] else ''
    rows.append(row)
a=pd.DataFrame(rows)
a.to_csv('paired.csv',index=False)
print(a.to_string(index=False))
df=pd.read_csv('results.csv')
print(df.groupby('mode').sum(numeric_only=True)[['contact','ego','neighbor','done','offAny','offE','strong_brake']])
for name in ['left0','occluded0','merge0']:
    folder=Path('camera')/name
    a,b=(load(folder/('111'+mode+'.json.gz')) for mode in ('full','ego'))
    assert np.array_equal(content(a),content(b))
    assert np.array_equal([t['frame']-a['log'][0]['frame'] for t in a['log']],np.arange(361))
    print('sensor synchronization and matched states',name,'PASS')
