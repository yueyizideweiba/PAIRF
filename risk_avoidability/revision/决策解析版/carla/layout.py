"""Road centre lines built from explicit OpenDRIVE lane sequences."""
import numpy as np
from pathlib import Path
from inventory import road
from collections import defaultdict
links={"Town05":{
    "left":("3/1","868/1","2/1 1071/1 1/1"),
    "right":("3/2","868/2","2/2 1071/2 1/2"),
    "cross":("44/1","967/1","43/1"),
    "turn":("44/1","911/1","2/1 1071/1 1/1"),
    "turnR":("43/-2","886/-1","2/2 1071/2 1/2"),
    "opp":("1/-2 1072/-2 2/-2","869/-2","3/-2"),
    "oppL":("1/-1 1072/-1 2/-1","892/-1","43/1"),
    "hleft":("37/-1","2344/-1","38/-1"),
    "hmid":("37/-2","2344/-2","38/-2"),
    "hright":("37/-3","2344/-3","38/-3"),
    "hopp":("38/2","2343/2","37/2"),
    "on":("28/1 2083/1 27/1","2363/1","38/-1"),
}}
U=np.arange(-1600,2201)/10
def axis(a,s):
    j=np.clip(10*s+1600,0,len(a)-1.000001)
    i=np.int32(j)
    return a[i]+np.asarray(j-i)[...,None]*(a[i+1]-a[i])
def coord(a,x,y):
    i=int(np.argmin((a[:,0]-x)**2+(a[:,1]-y)**2))
    dx,dy=x-a[i,0],y-a[i,1]
    q=a[i,2]
    return U[i]+dx*np.cos(q)+dy*np.sin(q),dy*np.cos(q)-dx*np.sin(q)
def cache(name):
    ws=defaultdict(list)
    for v in road(name).generate_waypoints(.15):
        p=v.transform.location
        ws['%d/%d'%(v.road_id,v.lane_id)].append((v.s*np.sign(-v.lane_id),p.x,p.y))
    roads={}
    for label,ops in links[name].items():
        raw=np.array([r[1:] for op in ops for k in op.split() for r in sorted(ws[k])])
        n=sum(len(ws[k]) for k in ops[0].split())
        ds=np.linalg.norm(np.diff(raw,axis=0),axis=1)
        assert ds.max()<.7,(name,label,ds.max(),raw[ds.argmax():ds.argmax()+2])
        s=np.r_[0,ds.cumsum()]-ds[:n].sum()
        x,y=(np.interp(U,s,z) for z in raw.T)
        h=np.unwrap(np.arctan2(np.gradient(y),np.gradient(x)))
        roads[label]=np.stack([x,y,h],axis=1)
        roads[label+'_range']=s[[0,-1]]
        print(name,label,s[0],s[-1],np.round(axis(roads[label],np.array([-20.,0.,10.,20.,30.,40.]))[:,:2],1).tolist())
    np.savez_compressed(name+'.npz',**roads)
if __name__=='__main__':
    for name in links:cache(name)
