"""Road centre lines built from explicit OpenDRIVE lane sequences."""
import numpy as np
from pathlib import Path
from inventory import road
from collections import defaultdict
links = {
    "Town01": {
      "turn":("19/1","195/1","12/1"),
      "go":("19/1","219/1","18/1 295/1 17/1 244/1 16/1"),
      "south":("16/-1 243/-1 17/-1 296/-1 18/-1","218/-1","19/-1 169/-1 6/1"),
      "right":("12/-1","201/-1","19/-1 169/-1 6/1"),
      "lt":("12/-1","209/-1","18/1 295/1 17/1 244/1 16/1"),
      "west":("16/-1 243/-1 17/-1 296/-1 18/-1","208/-1","12/1"),
    },
    "Town02":{
      "up":("0/-1","412/-1","1/-1 16/-1 12/1"),
      "down":("12/-1 16/1 1/1","411/1","0/1 2/1 18/-1"),
      "right":("0/-1","426/-1","4/-1 199/-1 5/-1 342/-1 6/-1"),
      "lt":("12/-1 16/1 1/1","437/1","4/-1 199/-1 5/-1 342/-1 6/-1"),
      "join":("5/1 200/1 4/1","433/1","0/1 2/1 18/-1"),
      "north":("5/1 200/1 4/1","447/1","1/-1 16/-1 12/1")
    },
    "Town10HD_Opt":{"curve":("20/4","338/1","14/1 933/1 13/1 469/1 5/-1")}
}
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
