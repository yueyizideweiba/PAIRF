"""Independently replay commands and check paired outcomes with actual sensor frames."""
from pathlib import Path
from controller import dt,length
from overlap import shared,protect
from permit import drive,can_resume
from temporal import choose
from roads27 import coord
import sys,tarfile,gzip,json,csv,os
import numpy as np
from collections import defaultdict
fields='scene junction law method first ego bg contact_pairs events dx end_E end_R end_T finish approach restart v_end steer_max'.split()
def readlog(tar):
 with tarfile.open(tar) as f:
  for p in f:
   if p.name.endswith('.json.gz'):
    yield p.name.split('/')[-2],json.loads(gzip.decompress(f.extractfile(p).read()))
def analyze(fname,all_test=False):
 roads=np.load('town27.npz')
 by=defaultdict(dict)
 for name,q in readlog(fname+'.tar'):
  if all_test and int(os.environ.get('PARTS','1'))>1 and list(json.load(open(fname+'.json'))).index(name)%int(os.environ['PARTS'])!=int(os.environ['PART']):continue
  log=q['log'];start=log[0]['frame'];spec=q['spec'];mode=q['mode']
  refs=[roads[r[0]] for r in spec['poses']]
  merge=fname in ('revisit','blind');lines=shared(refs) if merge else []
  assert spec==json.load(open(fname+'.json'))[name]
  traj=np.array([k['pos'] for k in log])
  xyz=np.array([k['xyz'] for k in log]);v=np.array([k['v'] for k in log])
  assert len(log)==361 and all(k['frame']==start+j and k['step']==j for j,k in enumerate(log))
  assert all(t[0]>=start and t[0]<=start+360 for t in q['collisions'])
  ids='ERTABCDFG'
  events={}
  for a,i,j,f in q['collisions']:
   assert i in ids and j in ids
   events.setdefault(''.join(sorted([i,j])),(a-start)/20.)
  bg=any('E' not in ij for ij in events);ego=any('E' in ij for ij in events)
  H=[];br=[]
  for t,row in enumerate(log):
    assert np.allclose(np.linalg.norm(xyz[t,:,4:],axis=-1),v[t])
    a=np.clip((v[t-1]-v[t])/dt,0.,4.) if t else np.zeros(9)
    H.append(np.array([traj[t],v[t],a]))
    if all_test:
     if t%6==0:
      last,info=choose(H,refs,spec['gaps'],mode)
      assert info['k']==row['info']['k']
     limit=protect(lines,traj[t],v[t]) if merge else None
     assert limit==row.get('limit')
     if limit is not None:last=max(limit,last)
     assert last==row['cmd'][0]
     if limit is None and last==0 and v[t,0]<7.8:
      assert can_resume(refs,traj[t],v[t])==bool(row['gas'][0])
    for i,lag in enumerate(spec['delay']):
     p,u,b=H[max(0,t-lag)]
     acc=drive(p[i]-p[i+1]-length,u[i+1]-u[i],b[i],u[i+1],spec['cruise'],spec['driver'])
     assert abs(row['cmd'][i+1]-max(0.,-acc))<1e-6
     assert abs(row['gas'][i+1]-max(0.,acc*.17))<1e-6
    br.append(row['cmd'][0])
  approach=np.where(np.array(br)>0)[0]
  start_go=next((r['step'] for r in log if r['gas'][0]>0 and v[r['step'],0]<1),-1)
  line=[name,spec['case'],spec['driver'],mode,min(events.values(),default=-1),int(ego),int(bg),len(events),' '.join(f'{k}@{t:.2f}' for k,t in events.items()),traj[-1,0]-traj[0,0],*traj[-1,:3],int(not events and traj[-1,0]>=40.),approach[0]/20 if len(approach) else -1,start_go/20 if start_go>=0 else -1,v[-1,0],max(abs(r['steer'][0]) for r in log)]
  by[name][mode]=np.array([xyz[0].ravel().tolist(),br],dtype=object),line
 if all_test and int(os.environ.get('PARTS','1'))>1:
  print(fname,len(by),'states',sum(map(len,by.values())),'replay complete')
  return
 expected=json.loads(Path(fname+'.json').read_text());assert set(by)==set(expected)
 with open(fname+'.csv','w') as f:
  w=csv.writer(f);w.writerow(fields)
  for key in sorted(by):
   records=by[key]
   assert set(records)==set(['full','direct','noP','ego','early'])
   for method in sorted(records):
    z,row=records[method]
    assert np.allclose(z[0],records['full'][0][0],atol=.001,rtol=0)
    w.writerow(row)
 import pandas as pd
 q=pd.read_csv(fname+'.csv')
 q['hit']=q['first']>=0
 print(q.groupby('method')[['hit','ego','bg','finish']].sum())
 print(q.groupby(['junction','law','method'])[['hit','ego','bg','finish']].sum())
 print('commands differ vs direct', sum(y['direct'][0][1]!=y['full'][0][1] for y in by.values()))
 print('delta vs ego',q.groupby('method').dx.mean())
 print(q[q.ego>0].iloc[:,:9].to_string(index=False))
if __name__=='__main__':
 os.chdir(Path(__file__).resolve().parent)
 for f in sys.argv[1:]:
  if not f.startswith('--'):analyze(f,'--commands' in sys.argv)
