"""From the project root risk_avoidability, build matched, track-continuous inputs."""
import os,sys
from pathlib import Path
import pandas as pd, numpy as np, shapely as sh
from multiprocessing import Pool
from scipy.spatial import cKDTree
import xml.etree.ElementTree as ET
import pyproj
from functools import lru_cache
from road_data import features,DOM
os.environ['PAIR_FROZEN_AXES']='1'
root=Path(os.environ.get('PAIR_INPUTS','/dev/shm/up26/inputs'))
study=Path(os.environ.get('PAIR_STUDY','revision/动作配对版/study'))
def raw(ds,r):
    folder=Path('highD_inD_exiD_rounD')/(ds+'-dataset')
    if ds=='highD':folder=folder/'highD-dataset-v1.0'
    pre=str(folder/'data'/f'{r:02d}_')
    meta=pd.read_csv(pre+'recordingMeta.csv').iloc[0]
    assert meta.frameRate==25
    cl=pd.read_csv(pre+'tracksMeta.csv').set_index('id' if ds=='highD' else 'trackId')['class'].str.lower()
    if ds=='highD':
        t=pd.read_csv(pre+'tracks.csv',usecols=range(8))
        t=t.rename(columns=dict(id='trackId',width='length',height='width'))
        t['xCenter']=t.x+t.length/2;t['yCenter']=t.y+t.width/2
        t['yaw']=np.arctan2(t.xVelocity,t.yVelocity)
        scale=.40567
    else:
        t=pd.read_csv(pre+'tracks.csv',usecols=range(11))
        t['yaw']=np.deg2rad(90-t.heading)
        scale=meta.orthoPxToMeter*dict(inD=12,rounD=10,exiD=6)[ds]
    return t.set_index(['trackId','frame'])[['xCenter','yCenter','yaw','width','length','xVelocity','yVelocity']],cl,scale
@lru_cache(60)
def geometry(ds,r):
    path=Path('highD_inD_exiD_rounD')/(ds+'-dataset')
    if ds=='highD':path=path/'highD-dataset-v1.0'
    row=pd.read_csv(path/'data'/f'{r:02d}_recordingMeta.csv').iloc[0]
    if ds=='highD':
        return sh.union_all([sh.box(-1e4,float(x.split(';')[0]),1e4,float(x.split(';')[-1])) for x in (row.upperLaneMarkings,row.lowerLaneMarkings)]),None
    osm=next((path/'maps/lanelet2').glob(f'{row.locationId}_*.osm')) if ds=='exiD' else path/'lanelets'/f'location{row.locationId}.osm'
    proj=pyproj.Transformer.from_crs(4326,32632,always_xy=True)
    root=ET.parse(osm)
    nodes={n.get('id'):np.array(proj.transform(float(n.get('lon')),float(n.get('lat'))))-[row.xUtmOrigin,row.yUtmOrigin] for n in root.findall('node')}
    ways={w.get('id'):[nodes[r.get('ref')] for r in w.findall('nd')] for w in root.findall('way')}
    roads=[]; axes=[]
    for r in root.findall('relation'):
        tags={t.get('k'):t.get('v') for t in r.findall('tag')}
        if tags.get('type')!='lanelet' or tags.get('subtype') not in ('road','highway'):continue
        sides={m.get('role'):ways[m.get('ref')] for m in r.findall('member') if m.get('type')=='way'}
        if ds=='inD' and r.get('id')=='-1766639':continue  # two left members, no right
        l,b=sides['left'],sides['right']
        if np.linalg.norm(l[0]-b[-1])<np.linalg.norm(l[0]-b[0]):b=b[::-1]
        roads.append(sh.Polygon(l+b[::-1]).buffer(0))
        axes.append((l,b))
    return sh.union_all(roads),axes

def lane(axes,pos,R,v):
    # Align the two boundaries by fractional arc length. Axial directions are
    # undirected because some source polylines use the opposite orientation.
    if not axes:return np.zeros((len(pos),36),'f')
    samples=[]
    for a,b in axes:
        l,r=sh.LineString(a),sh.LineString(b)
        if min(l.length,r.length)<1e-5:continue
        u=np.linspace(0,1,max(3,int(max(l.length,r.length)/.7)+1))
        x,y=[sh.get_coordinates(sh.line_interpolate_point(t,u,normalized=True)) for t in (l,r)]
        z=(x+y)/2
        g=np.gradient(z,axis=0)
        w=np.linalg.norm(x-y,axis=-1)
        ok=(w>1.5)&(w<12)&(np.linalg.norm(g,axis=1)>.05)
        samples.append(np.column_stack([z,g/np.maximum(1e-6,np.linalg.norm(g,axis=1,keepdims=True)),w])[ok])
    l=np.concatenate(samples)
    p=pos[:,None]+v[:,None,None]*np.linspace(0,3,6)[None,:,None]*R[:,None,:,0]
    d,i=cKDTree(l[:,:2]).query(p)
    f=l[i]; c,s=np.moveaxis(f[:,:,2:4]@R,-1,0); rel=(f[:,:,:2]-p)@R
    ok=(d<5)
    return (np.stack([rel[:,:,0]/5,rel[:,:,1]/5,c*c-s*s,2*c*s,f[:,:,4]/6,ok],-1)*ok[...,None]).reshape(len(pos),-1).astype('f')

def encode(ds,r,a,id,f,i):
    j=i[:,None]+np.arange(-19,1)
    valid=(j>=0)&(id[j]==id[i,None]); past=a[j]
    def loc(ix):return np.column_stack([a[ix,:2],f[ix]*1000.])
    sub=np.flatnonzero(np.isin(f,np.unique(f[i])))
    dist,near=cKDTree(loc(sub)).query(loc(i),k=5,distance_upper_bound=60.)
    ix=sub[np.minimum(near[:,1:],len(sub)-1)]
    mask=np.isfinite(dist[:,1:])&(ix!=i[:,None])
    nb=a[ix];nb[~mask]=np.nan
    area,axes=geometry(ds,r)
    x,m,R,pos,v=features(past,valid,nb,ds,area)
    offsets=np.array([-19,-15,-10,-5,0])
    h=ix[:,:,None]+offsets
    ok=mask[:,:,None]&(h>=0)&(id[h]==id[ix][:,:,None])&(f[h]==f[i,None,None]+offsets)
    other=a[h]; selfpast=a[i[:,None,None]+offsets]
    ok&=valid[:,None,offsets+19]
    rel=(other[...,:2]-selfpast[...,:2])@R[:,None]/20
    dv=(other[...,5:]-selfpast[...,5:])@R[:,None]/10
    trend=(other[...,5:]-other[:,:,-1:,5:])@R[:,None]/2
    social=np.concatenate([rel,dv,trend,ok[...,None]],-1).clip(-3,3)*ok[...,None]
    assert np.allclose(social[:,:,-1,:4].reshape(len(i),-1),x[:,-16:],atol=1.e-6)
    direction=lane(axes,pos,R,v)
    return x,m,R,pos,v,social,direction

def build(job):
    ds,r,part=job
    dest=root/f'{part}_{ds}_{r}.npz'
    if dest.exists():return
    df,cl,_=raw(ds,r)
    a=df.to_numpy();id,f=[df.index.get_level_values(j).values for j in (0,1)]
    assert ((np.diff(id)!=0)|(np.diff(f)==1)).all()
    if part=='test':
        t=targets[(targets.ds==ds)&(targets.r==r)]
        i=df.index.get_indexer(pd.MultiIndex.from_arrays([t.id,t.f]))
        assert min(i)>=0 and np.all(id[i]==id[i+75])
    else:
        rng=np.random.default_rng(137+1000*DOM.index(ds)+r)
        potential=np.flatnonzero((id[:-75]==id[75:])&(f[:-75]%5==0))
        weight=np.where(np.linalg.norm(a[potential,5:],axis=1)<.5,.1,1.)
        i=np.sort(rng.choice(potential,min(len(potential),8000 if part=='train' else 2200),replace=False,p=weight/weight.sum()))
    x,m,R,pos,v,social,direction=encode(ds,r,a,id,f,i)
    gt=(a[i[:,None]+np.arange(5,76,5),:2]-pos[:,None])@R
    np.savez(dest,x=x,m=m,R=R,pos=pos,v=v.astype('f'),gt=gt.astype('f'),ids=np.stack([id[i],f[i]],1),social=social.astype('f'),direction=direction)
    print(dest.name,len(i),flush=True)
if __name__=='__main__':
    root.mkdir(exist_ok=True,parents=True)
    train=[(ds,r+int(ds=='highD'),part) for part,indices in [('train',range(6)),('val',range(6,8)),('cal',range(8,10))] for r in indices for ds in DOM if not (ds=="rounD" and r<2)]
    if '--train-only' in sys.argv:
        with Pool(4) as pool:
            pool.map(build,train,chunksize=1)
        sys.exit(0)
    targets=pd.read_csv(study/'accuracy3.csv.gz').query("model=='map'").drop_duplicates(['ds','r','f','id'])
    test=[(ds,int(r),'test') for ds,r in targets.groupby(['ds','r']).groups]
    assert set(t[:2] for t in train).isdisjoint(t[:2] for t in test)
    with Pool(4) as pool:pool.map(build,train+test,chunksize=1)
