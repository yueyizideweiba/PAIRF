"""Supplemental freeway convergence screen. Only the first frame and static lane vertices."""
from screen import *
w=pd.read_csv(B/'waymo_pool.csv')
u=pd.read_csv(B/'role_pool.csv')
p=w[w.j.isin(u.parent)&~w.j.isin(u[u.selected].parent)&(w.speed>=6)&(w.moving>=2)]
records=[]
for q in p.itertuples():
 a=orjson.loads(gzip.decompress(opener(q.j).read_bytes()))
 lane=[row for row in a['roads'] if row['type']=='lane' and row['map_element_id']!=3 and len(row['geometry'])>5]
 freeway=sum(int(row['map_element_id']==1) for row in lane)
 xy=np.array([q.x,q.y]);theta=a['objects'][q.ego]['heading'][0];d=np.array([cos(theta),sin(theta)])
 segs=[np.array([(t['x'],t['y']) for t in row['geometry']])-xy for row in lane]
 score=0;i=j=-1
 for m,l in enumerate(segs):
    endpoint=l[-1];u0=l[-1]-l[-5]
    if np.linalg.norm(endpoint)>120 or endpoint@d<0 or u0@d<.6*np.linalg.norm(u0):continue
    for n,r in enumerate(segs):
        if n==m:continue
        points=np.linalg.norm(r-endpoint,axis=1);h=points.argmin()
        if h<5 or points[h]>3.5:continue
        u1=r[h]-r[h-5]
        if u1@u0<.92*np.linalg.norm(u0)*np.linalg.norm(u1):continue
        dist=np.linalg.norm(r[:h+1]-r[h],axis=1);dt=np.linalg.norm(l-endpoint,axis=1)
        if dt.max()<16 or dist.max()<16:continue
        w0=l[abs(dt-25).argmin()];w1=r[abs(dist-25).argmin()]
        span=np.linalg.norm(w0-w1)
        if span<points[h]+2.2 or span<4:continue
        if min(np.linalg.norm(l,axis=1).min(),np.linalg.norm(r,axis=1).min())>8:continue
        if span>score:score=span;i=m;j=n
 records.append(dict(j=q.j,scenario=q.scenario,ego=q.ego,freeway=freeway,score=score,speed=q.speed,lanes=' '.join(str(lane[t]['id']) for t in (i,j)) if i!=-1 else ''))
x=pd.DataFrame(records);x.to_csv(B/'ramp_pool.csv',index=False)
print(len(x),sum(x.freeway>0),sum(x.score>0))
print(x[x.score>0].to_string(index=False))
