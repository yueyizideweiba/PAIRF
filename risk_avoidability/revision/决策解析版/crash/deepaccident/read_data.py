"""Read DeepAccident validation labels in world coordinates, at recorded 10 Hz."""
from pathlib import Path
import sys,gzip,hashlib,pickle,json,zipfile
import numpy as np, pandas as pd
from unp import read
T0=30
def parse(p):
    fields=p.read_text().splitlines()
    t0=fields[0].split()
    ids={k:int(v) for k,v in zip(['ego','ego_behind','other','other_behind'],fields[2].split(':')[-1].split())}
    at=int(t0[-1])
    tx=int(t0[1]);ty=int(t0[3])
    roles=fields[1].split(':')[-1].split()
    texts=sorted(p.parent.parent.glob('ego_vehicle/label/'+p.stem+'/*.txt'))
    frames=[int(f.stem.split('_')[-1]) for f in texts]
    assert np.all(np.diff(frames)==1) and len(frames)>0
    rows=[]
    static={}
    for f,i in zip(texts,frames):
        a=read(str(f).replace('/label/','/calib/').replace('.txt','.pkl'))
        tm=a['ego_to_world']@a['lidar_to_ego']
        yaw0=np.arctan2(tm[1,0],tm[0,0])
        for line in f.read_text().splitlines()[1:]:
            t=line.split()
            if len(t)<12:continue
            x,y,z,L,W,H,theta,vx,vy=map(float,t[1:10])
            tid=int(t[10])
            X,Y,Z=(tm@np.array([x,y,z,1.]))[:3]
            if tid==-100:tid=ids['ego']
            if tid==-1:
                # Untracked parked props. Use a spatial key confined to the current scenario.
                key=(round(X,1),round(Y,1),round(Z,1))
                tid=static.setdefault(key,-10000-len(static))
            rows.append((i,tid,X,Y,Z,L,W,H,theta+yaw0,t[0],int(t[12]=='True')))
    d=pd.DataFrame(rows,columns='f id x y z L W H yaw cls visible'.split())
    assert not d.duplicated(['f','id']).any()
    meta=dict(name=p.stem,group=p.parent.parent.name,town=p.stem.split('_')[0],source_stamp=at,ids=ids,roles=roles,first=frames[0],last=frames[-1],target1=tx,target2=ty,object1=t0[2],object2=t0[4],ego=fields[5].split(':')[-1].strip(),other=fields[6].split(':')[-1].strip(),junction=fields[3].split(':')[-1].strip())
    return d,meta
def short(name):
    return name.replace('_type001_subtype000','_').replace('scenario000','')
if __name__=='__main__':
    Path('tracks').mkdir(exist_ok=True)
    allmeta=[]
    with zipfile.ZipFile('split.zip') as z:
        keys=[tuple(x.split()) for x in z.read('val.txt').decode().strip().splitlines()]
    for group,name in keys:
        path=Path('raw')/group/'meta'/(name+'.txt')
        data,m=parse(path)
        uid=short(name)+('_n' if group.endswith('normal') else '_a')
        data.to_csv('tracks/'+uid+'.csv.gz',index=False)
        allmeta.append(dict(uid=uid,**m))
    Path('tracks/labels.json').write_text(json.dumps(allmeta,indent=2))
    print(len(allmeta),len({m['name'] for m in allmeta}),sorted({m['town'] for m in allmeta}))
