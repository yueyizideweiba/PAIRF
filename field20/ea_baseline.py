"""Call EA 0.3.0 upstream, not a distance-based approximation."""
import os,math,pickle,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from evasive_acceleration import RoadUserState,compute_ea
out=Path(__file__).resolve().parent/'study'
def state(s):
    v,z=s.velocity
    return RoadUserState(x=s.position[0],y=s.position[1],speed=math.hypot(v,z),
         heading=math.pi/2-s.yaw,length=s.dimensions[2],width=s.dimensions[0],yaw_rate=0.)
def calc(args):
    ds,r,e,f,a,b=args
    return ds,r,e,f,len(b),max(compute_ea(a,o,T_total=3.) for o in b)
if __name__=='__main__':
    from multiprocessing import Pool
    s=pd.read_csv('revision/paper/study/spatial.csv').set_index(['ds','r','e','f'])
    tasks=[]
    for path in sorted(Path('/tmp/pair_field_locations' if 'site' in sys.argv else '/tmp/pairstudy-v1').glob('*_*')):
        ds,r,rows=pickle.loads(path.read_bytes())
        for e,j,p in rows:
            if 'all' not in sys.argv and (ds,r,e,j['frame']) not in s.index:continue
            tasks.append((ds,r,e,j['frame'],state(p[0][0]),[state(pair[1]) for pair in p]))
    print(len(tasks),flush=True)
    start=time.time()
    print(calc(tasks[0]),time.time()-start,flush=True)
    with Pool(4) as pool:
        rows=[]
        for k,x in enumerate(pool.imap(calc,tasks,chunksize=8)):
            rows.append(x)
            if k%100==0:print(k,time.time()-start,flush=True)
    pd.DataFrame(rows,columns='ds r e f pairs EA'.split()).to_csv(out/('ea_site.csv' if 'site' in sys.argv else 'ea_all.csv' if 'all' in sys.argv else 'ea.csv'),index=False)
