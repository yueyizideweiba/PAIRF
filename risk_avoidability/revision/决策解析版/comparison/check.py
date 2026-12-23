"""Whole-vehicle support, contact events and matched trajectories."""
import numpy as np,json,gzip,shapely,csv,sys
from pathlib import Path
from itertools import combinations
from functools import lru_cache
from collections import Counter
from scipy.spatial.transform import Rotation

@lru_cache(None)
def roads(town):
    strips=[]
    for a in np.load(town+'_lanes.npz').values():
        pairs=a.reshape(2,-1,2)
        u,v=pairs[0],pairs[1,::-1]
        # Close up to two 8-cm sampling intervals of gap at longitudinal
        # joins, with no lateral buffer. Keep uncompensated checks too.
        for sign in [0,-1]:
            i=1 if sign==0 else -2
            direction=u[sign]+v[sign]-u[i]-v[i]
            direction=.085*direction/max(1e-9,np.linalg.norm(direction))
            u[sign]+=direction
            v[sign]+=direction
        strips.append(shapely.Polygon(a).buffer(0.))
    r=shapely.union_all(strips)
    shapely.prepare(r)
    return r
def footprint(xyz,boxes):
    xyz,boxes=np.asarray(xyz),np.asarray(boxes)
    T,N=xyz.shape[:2]
    boxes=np.broadcast_to(boxes,(N,6))
    # CARLA rotation: Rz(yaw) Ry(-pitch) Rx(-roll).
    rotations=Rotation.from_euler('ZYX',(xyz[:,:,[3,6,7]]*[1,-1,-1]).reshape(-1,3),degrees=True).as_matrix().reshape(T,N,3,3)
    signs=np.indices((2,2,2)).reshape(3,8).T*2-1
    local=boxes[:,None,:3]+signs[None]*boxes[:,None,3:]
    world=np.einsum('tnij,nkj->tnki',rotations,local)+xyz[:,:,None,:3]
    return shapely.convex_hull(shapely.multipoints(world[...,:2]))
def evaluate(filepath):
    a=json.load(gzip.open(filepath))
    labels='EXYABC'
    log=a['log']
    first=log[0]['frame']
    events=sorted((z[0]-first,''.join(sorted(z[1:3]))) for z in a['collisions'])
    time=events[0][0] if events else len(log)-1
    pairs=sorted(set(p for t,p in events))
    events0=sorted(set(p for t,p in events if t==time))
    xy=np.array([t['xyz'] for t in log])
    poly=footprint(xy,a['boxes'])
    road=roads(a['spec']['town'])
    off=~shapely.covers(road,poly)
    outside=np.zeros(off.shape)
    if off.any():outside[off]=shapely.area(shapely.difference(poly[off],road))
    parts=list(combinations(range(poly.shape[1]),2))
    di=np.array([shapely.distance(poly[:,i],poly[:,j]) for i,j in parts])
    sim=log[:time+1]
    infos=[t['info'] for t in sim if t['info']]
    changes=[z for z in infos if z['nominal']!=z['k']]
    spec=a['spec'];mode=a['mode'];v=np.array([t['v'][0] for t in sim])
    speed=np.array([t['v'][0] for t in log])
    event_free=np.array([t['pos'][0] for t in log])
    cross={'left':25,'right':25,'hmid':30,'hleft':30}[spec['poses'][0][0]]
    passage=next((t['step']/20. for t in sim if t['pos'][0]>=cross),None)
    first_miss=next((k/20. for k,b in enumerate(off[:,0]) if b),None)
    changes_lat=[t for t in sim if t['lat'] is not None and abs(t['lat'])>.01]
    c0=infos[0] if infos else None
    infos_hit=[t['info'] for t in log if t['info']]
    extra=[z['extra'][z['k']] for z in infos]
    residual=[z['multi'][z['k']] for z in infos]
    # Only pre-impact 0.5 s speed differences measure braking.
    pre=speed[:time] if events else speed
    peak=max([0]+((pre[:-10]-pre[10:])*2.).tolist())
    delayed=next((t['step']*.05 for t in sim if t['cause'][0]=='brake'),None)
    yaw=abs(xy[:time+1,0,3]-xy[0,0,3])
    return dict(scene=filepath.parent.name,mode=mode,town=spec['town'],initial_threat=labels[c0['primary']] if c0 else '',
       ego=int(any('E' in p for p in pairs)),neighbor=int(any(len(p)==2 and 'E' not in p for p in pairs)),static=int(any('static' in p for p in pairs)),contact=int(bool(pairs)),
       first=time/20. if events else None,initial='|'.join(events0),pairs='|'.join(pairs),
       ex=int('EX' in pairs),ey=int('EY' in pairs),done=int(not pairs and passage is not None),passage=passage,
       position=round(event_free[-1],3),min_gap=round(di.min(),4),ego_gap=round(di[:5].min(),4),
       gapX=round(di[0].min(),4),gapY=round(di[1].min(),4),gapA=round(di[2].min(),4),strong_brake=int(peak>=4.),peak=round(peak,3),
       min_speed=round(min(v),3),initial_speed=round(v[0],3),initial_request=log[0]['cmd'][0],
       first_brake=delayed,turn=changes_lat[0]['step']/20. if changes_lat else None,
       state_changes=len(changes),decisions=len(infos),largest_increment=max(extra) if extra else None,
       max_ego_score=max(residual) if residual else None,offE=int(off[:time+1,0].sum()),offAny=int(off[:time+1].sum()),
       offE_area=round(outside[:time+1,0].max(),12),offAny_area=round(outside[:time+1].max(),12),
       all_off=int(off.sum()),firstMiss=first_miss,affected='|'.join(l for l,b in zip(labels,off.any(0)) if b),
       lateral=round(max([t['err'][0] for t in sim],key=abs),4),max_yaw=round(yaw.max(),2),
       neighbor_braking=sum(1 for i in range(1,6) if any(t['cmd'][i] < -1. and t['cause'][i] not in ['park','free'] for t in sim)))
def save(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    files=sorted(Path(sys.argv[1]).glob('*/*.json.gz'))
    out=[evaluate(f) for f in files]
    save(sys.argv[2],out)
    for z in out:
        if z['mode']=='full':print(z)
