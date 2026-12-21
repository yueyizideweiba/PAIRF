from pathlib import Path
import gzip, os,json
import numpy as np,pandas as pd
v=Path(os.environ['V'])
o=Path(os.environ['O'])
def first(mask):
    return round(int(np.argmax(mask))*.04,2) if np.any(mask) else None
results=[]
for f in sorted((o/'study/traces').glob('main_*.npz')):
 d=np.load(f)
 a,b=d['bufferplain'],d['buffer']
 n=min(len(a),len(b))
 row={'source':f.name}
 for name,k in [('E',0),('R',2),('C',3)]:
    row[name+'_first_delta_s']=first(np.max(abs(a[:n,k,:4]-b[:n,k,:4]),axis=-1)>1e-6)
 for name,t in [('without',a),('with',b)]:
    gap=d['buffer'+('plain' if name=='without' else '')+'gap'][:n,5]
    row.update({name+'_switched_leader_s':first(abs(t[:,0,1])>=1.85),name+'_lateral_m':abs(t[:n,0,1]).max(),
     name+'_rear_speed':t[n-1,2,2],name+'_min_gap_RC':min(gap),name+'_end_gap_RC':gap[-1],name+'_first_contact_RC_s':first(gap<=0)})
 results.append(row)
a=pd.DataFrame(results);print(a.round(3).to_string(index=False));a.to_csv('route_audit.csv',index=False)
b=json.load(gzip.open(os.environ.get('SCENE7839','/dev/shm/pub21/raw/7839.json.gz')))['objects'][7]
assert b['id']==2108 and all(b['valid'][:83])
rows=[]
def add(label,h,xy):
 def angle(d):return np.rad2deg(abs(np.angle(np.exp(1j*np.diff(d)))))
 turn=angle(h)
 headings=np.diff(xy,axis=0)
 course=angle(np.arctan2(headings[:,1],headings[:,0]))
 rows.append(dict(source=label,id=2108,n=83,stepsOver10deg=(turn>10).sum(),turn_max_deg=turn.max(),course_max_deg=course.max(),turn_mean_deg=np.mean(turn)))
add('Waymo',b['heading'][:83],np.array([[u['x'],u['y']] for u in b['position'][:83]]))
for label in ['matched','without']:
 d=np.load(v/f'study/x21pub/traces/7839_ppo_{label}.npz')
 t=d['trace'][:83,7]
 assert (t[:,8]==2108).all() and d['ego']==30
 add(label,t[:,4],t[:,:2])
r=pd.DataFrame(rows);print(r.to_string(index=False));r.to_csv('heading_audit.csv',index=False)
