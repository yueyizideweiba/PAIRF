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
    labels='ERTABCDF'
    log=a['log']
    first=log[0]['frame']
    events=sorted((z[0]-first,''.join(sorted(z[1:3]))) for z in a['collisions'])
    time=events[0][0] if events else len(log)-1
    pairs=sorted(set(p for t,p in events))
    events0=sorted(set(p for t,p in events if t==time))
    sim=log[:time+1]
    xy=np.array([t['xyz'] for t in sim])
    poly=footprint(xy,a['boxes'])
    road=roads(a['spec']['town'])
    off=~shapely.covers(road,poly)
    outside=np.zeros(off.shape)
    if off.any():outside[off]=shapely.area(shapely.difference(poly[off],road))
    # The min gap metric includes parked vehicles and the walker's cylinder.
    parts=list(combinations(range(poly.shape[1]),2))
    di=np.array([shapely.distance(poly[:,i],poly[:,j]) for i,j in parts])
    if log[0]['walk'] is not None:
        w=shapely.buffer(shapely.points(np.array([t['walk'][:2] for t in sim])),.19)
        di=np.r_[di,np.array([shapely.distance(poly[:,i],w) for i in range(8)])]
    ego_gap=di[:7].min()
    if len(di)>28:ego_gap=min(ego_gap,di[28].min())
    infos=[t['info'] for t in sim if t['info']]
    changes=[z for z in infos if z['r']!=z['k']]
    spec=a['spec'];mode=a['mode'];v=np.array([t['v'][0] for t in sim])
    abspeak=np.max(np.maximum(0,-np.diff(v)*20.))
    passage=next((t['step']/20. for t in sim if t['pos'][0]>=40.),None)
    first_miss=next((k/20. for k,b in enumerate(off[:,0]) if b),None)
    return dict(scene=filepath.parent.name,mode=mode,town=spec['town'],ego=int(any('E' in p for p in pairs)),neighbor=int(any('E' not in p for p in pairs)),contact=int(bool(pairs)),first=time/20. if events else None,initial='|'.join(events0),pairs='|'.join(pairs),done=int(not pairs and log[-1]['pos'][0]>=40.),passage=passage,position=round(log[-1]['pos'][0],3),min_gap=round(di.min(),3),ego_gap=round(ego_gap,3),strong_brake=int(abspeak>=4.),peak=round(abspeak,3),min_speed=round(min(v),3),intervene=len(changes),decisions=len(infos),offE=int(off[:,0].sum()),offAny=int(off.sum()),offE_area=round(outside[:,0].max(),4),offAny_area=round(outside.max(),4),firstMiss=first_miss,affected='|'.join(l for l,b in zip(labels,off.any(0)) if b),max_lateral_error=round(np.abs([t['err'][0] for t in sim]).max(),4),walk_R=sum(t['cause'][1]=='walk' for t in sim),walk_T=sum(t['cause'][2]=='walk' for t in sim),conflict_frames=sum(c.startswith('conflict') for t in sim for c in t['cause'][1:]))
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
        if z['mode']=='111full':print(z)
