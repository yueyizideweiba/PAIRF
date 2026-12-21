"""Paired maneuver queries in the ego's initial forward / lateral basis.
The signed lateral coordinate is defined algebraically to allow highD's
downward image axis. Never infer lane legality from polygon containment.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from functools import lru_cache
import pickle,xml.etree.ElementTree as ET
import shapely as sh
import pyproj
from experiments.solver.path_contact import inputs,quadrature
from experiments.solver.paired_braking import longitudinal
out=Path(__file__).resolve().parent/'study'
import os as _os
tmp=Path(_os.environ.get('PAIR_MAIN','/tmp/pairstudy-v1'))
dt=.04
ts=np.arange(1,76)*dt
B=np.tile(np.arange(4)*2.,5)
L=np.repeat([0.,1.8,-1.8,3.5,-3.5],4)
comfort=(B<=2)&(abs(L)<=1.8)
order=np.argsort(B**2+L**2,kind='stable')
brake=(L==0)
def recorded(ds,r):
    """Use a new per-recording result if present, else the verified archive."""
    import zipfile
    p=out/f'{ds}_{r}.csv.gz'
    if p.exists():
        return pd.read_csv(p)
    with zipfile.ZipFile(out/'recordings.zip') as archive, archive.open(p.name) as f:
        return pd.read_csv(f,compression='gzip')

def poses(es):
    v=np.linalg.norm([e.velocity for e in es],axis=1)
    yaw=np.where(v>1.e-6,np.arctan2(*np.array([e.velocity for e in es]).T),[e.yaw for e in es])
    h=v[:,None,None,None]
    d=longitudinal(v,ts)[:,:,np.arange(20)%4]
    s=np.maximum(0,d-h*np.array([.7,1.1])[None,:,None,None])
    span=np.maximum(2*h,.001)
    amp=np.sign(L)[:,None]*np.minimum(.32,np.minimum(.12,abs(L)[:,None]/np.maximum(h*h,.0001))*span/np.pi)
    ang=amp*np.sin(np.pi*np.minimum(1,s/span))**2
    mid=.5*(ang+np.roll(ang,1,-1))
    mid[...,0]=0.
    global_angle=mid+yaw[:,None,None,None]
    diff=np.diff(d,axis=-1,prepend=0)
    def vec(theta):return np.stack([np.sin(theta),np.cos(theta)],-1)
    xy=np.array([e.position for e in es])[:,None,None,None]+np.cumsum(diff[...,None]*vec(global_angle),axis=-2)
    return xy,ang+yaw[:,None,None,None],ang,d

def classify(W,valid,limit=.05):
    daily=valid&comfort
    risk=np.where(valid,W,np.inf)
    wc=np.where(daily,W,np.inf).min(-1)
    we=risk.min(-1)
    phase=np.select([~valid[...,0],W[...,0]<=limit,wc<=limit,we<=limit],[-1,0,1,2],default=3)
    # Prefer the least demanded action of the first qualifying tier. When
    # there is none, minimize worst contact on the available set.
    ok=(risk<=limit)&np.where((wc<=limit)[...,None],comfort,True)
    selected=np.where(ok.any(-1),order[ok[...,order].argmax(-1)],order[risk[...,order].argmin(-1)])
    return wc,we,phase,np.where(valid.any(-1),selected,-1)

def transformed(parts,pose,idx):
    es,os,pr,gt,k=zip(*parts)
    u,R=inputs(es,os,pr)
    xy,angle,theta,d=[a[idx].reshape(len(parts),40,75,*a.shape[4:]) for a in pose]
    q=np.repeat(u[:,:1],40,axis=1)
    c=np.cos(theta)[:,:,None];s=np.sin(theta)[:,:,None]
    dist=np.einsum('batx,bxy->baty',xy-np.array([e.position for e in es])[:,None,None],R)
    q[...,0]+=(d[:,:1]-dist[...,0])[:,:,None]
    q[...,1]-=dist[...,1][:,:,None]
    for x,y in [(0,1),(2,15),(3,6),(5,4)]:
        a=q[...,x].copy();b=q[...,y].copy()
        q[...,x]=a*c+b*s;q[...,y]=b*c-a*s
    ow,_,ol=np.array([o.dimensions for o in os]).T[:,:,None,None,None]/2
    ew,_,el=np.array([e.dimensions for e in es]).T[:,:,None,None,None]/2
    C,D=abs(q[...,5]),abs(q[...,4])
    for j,support in enumerate([el+C*ol+D*ow,ew+D*ol+C*ow,ol+C*el+D*ew,ow+D*el+C*ew]):
        q[...,7+j]=support
    q[...,12:15]=q[...,7:10]+(u[:,:1,...,12]-u[:,:1,...,7])[...,None]
    if all(g is None for g in gt):
        return q,None  # online scoring needs no measured neighbor future
    gt=np.stack(gt)
    dx,dz=np.moveaxis(gt[:,None,:,:2]-xy,-1,0)
    h=gt[:,None,:,2];C=abs(np.cos(h-angle));S=abs(np.sin(h-angle))
    def sep(a,l,w,other_l,other_w):
        f=abs(dx*np.sin(a)+dz*np.cos(a))-l[...,0]-C*other_l[...,0]-S*other_w[...,0]
        g=abs(dx*np.cos(a)-dz*np.sin(a))-w[...,0]-S*other_l[...,0]-C*other_w[...,0]
        return np.maximum(f,g)
    truth=np.maximum(sep(h,ol,ow,el,ew),sep(angle,el,ew,ol,ow)).min(-1)
    return q,truth

@lru_cache(60)
def surface(ds,r):
    path=Path('highD_inD_exiD_rounD')/(ds+'-dataset')
    if ds=='highD':path=path/'highD-dataset-v1.0'
    row=pd.read_csv(path/'data'/f'{r:02d}_recordingMeta.csv').iloc[0]
    if ds=='highD':
        return sh.union_all([sh.box(-1e4,float(x.split(';')[0]),1e4,float(x.split(';')[-1])) for x in (row.upperLaneMarkings,row.lowerLaneMarkings)])
    osm=next((path/'maps/lanelet2').glob(f'{row.locationId}_*.osm')) if ds=='exiD' else path/'lanelets'/f'location{row.locationId}.osm'
    proj=pyproj.Transformer.from_crs(4326,32632,always_xy=True)
    root=ET.parse(osm)
    nodes={n.get('id'):np.array(proj.transform(float(n.get('lon')),float(n.get('lat'))))-[row.xUtmOrigin,row.yUtmOrigin] for n in root.findall('node')}
    ways={w.get('id'):[nodes[r.get('ref')] for r in w.findall('nd')] for w in root.findall('way')}
    roads=[]
    for r in root.findall('relation'):
        tags={t.get('k'):t.get('v') for t in r.findall('tag')}
        if tags.get('type')!='lanelet' or tags.get('subtype') not in ('road','highway'):continue
        sides={m.get('role'):ways[m.get('ref')] for m in r.findall('member') if m.get('type')=='way'}
        if ds=='inD' and r.get('id')=='-1766639':continue  # two left members, no right
        l,b=sides['left'],sides['right']
        if np.linalg.norm(l[0]-b[-1])<np.linalg.norm(l[0]-b[0]):b=b[::-1]
        roads.append(sh.Polygon(l+b[::-1]).buffer(0))
    return sh.union_all(roads)

def road_test(es,pose,area):
    sh.prepare(area)
    xy,ang=pose[:2]
    ang=np.concatenate([ang[...,:1],ang],axis=-1)
    start=np.array([e.position for e in es])[:,None,None,None,:]
    xy=np.concatenate([np.broadcast_to(start,(*ang.shape[:-1],1,2)),xy],axis=-2)
    w,_,l=np.array([e.dimensions for e in es]).T[:,:,None,None,None,None]/2
    dx=np.sin(ang)[...,None];dz=np.cos(ang)[...,None]
    A=l*np.array([-1,-1,1,1]);B=w*np.array([-1,1,1,-1])
    corners=xy[...,None,:]+np.stack([A*dx+B*dz,A*dz-B*dx],-1)
    ok=sh.intersects_xy(area,*np.moveaxis(corners,-1,0)).all(-1)
    mask=ok.all(-1)
    if mask.any():mask[mask]=sh.covers(area,sh.polygons(corners[mask])).all(-1)
    return mask.all(1),ok[:,0,0,0]

def run(ds,r,rows,n=128):
    area=surface(ds,r);res=[]
    for k in range(0,len(rows),24):
        sub=rows[k:k+24]
        es=[p[0][0] for e,r0,p in sub]
        pose=poses(es)
        road,start=road_test(es,pose,area)
        parts=[v for e,r0,p in sub for v in p]
        idx=np.repeat(np.arange(len(sub)),[len(p) for e,r0,p in sub])
        q,sat=transformed(parts,pose,idx)
        vals=[v[...,0].clip(0,1).reshape(-1,2,20) for v in quadrature(q,[[0.,0.]],n,transitions=True)]
        for i,(e,r0,p) in enumerate(sub):
            prob,h=[v[idx==i].transpose(1,2,0) for v in vals]
            margin=sat[idx==i].reshape(-1,2,20).transpose(1,2,0)
            assert np.allclose(prob[0,0],prob[1,0])
            w=(1-(1-prob).prod(-1)).max(0)
            g=(prob-prob[:,:1]).max((0,2))
            a=h.max((0,2))
            hit=margin<=0
            anyhit=hit.any((0,2))
            new=(hit&~hit[:,:1]).any((0,2))
            removed=(~hit&hit[:,:1]).any((0,2))
            res.append(pd.DataFrame(dict(ds=ds,r=r,e=e,f=r0['frame'],action=np.arange(20),b=B,lat=L,road=road[i],start=start[i],
                w=w,g=g,h=a,hit=anyhit,new=new,removed=removed,margin=margin.min((0,2)),n=len(p),v=np.linalg.norm(es[i].velocity))))
    return pd.concat(res,ignore_index=True)

if __name__=='__main__':
    for path in sorted(tmp.glob('*_*')):
        ds,r,rows=pickle.loads(path.read_bytes())
        f=out/f'{ds}_{r}.csv.gz'
        if f.exists():continue
        d=run(ds,r,rows)
        d.to_csv(f,index=False)
        print(ds,r,len(rows),d.query('action==0')[['road','start','hit']].sum().tolist(),flush=True)
