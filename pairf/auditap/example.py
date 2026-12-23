"""Inspect the differences among instantaneous, first-entry and cumulative weights in Figure 8."""
from pathlib import Path
import sys,os
out=Path(__file__).resolve().parent
pkg=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else out.parent
project=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else pkg/'project'
sys.path.insert(0,str(pkg/'predict'))
os.chdir(project)
from replay import raw,encode,geometry,state,predict,expit,softmax,dims,sh
from experiments.solver.path_contact import inputs,ref
import pandas as pd,numpy as np
ds,r,f,ego='rounD',21,21205,556
df,cls,_=raw(ds,r)
a=df.to_numpy();ids,frames=[df.index.get_level_values(j).values for j in (0,1)]
e=df.index.get_loc((ego,f));ix=np.where((frames==f)&(ids!=ego))[0];dist=np.linalg.norm(a[ix,:2]-a[e,:2],axis=-1)
i=ix[np.argsort(dist)[:5]];i=i[np.linalg.norm(a[i,:2]-a[e,:2],axis=-1)<=60.]
x,m,R,pos,v,soc,direc=encode(ds,r,a,ids,frames,i);area=geometry(ds,r)[0]
mask=(v>.5)&~cls.loc[ids[i]].isin(dims).to_numpy()&sh.intersects_xy(area,*pos.T)
_,xy,d,l,u,ok,p=predict(dict(x=x,m=m,R=R,pos=pos,v=v.astype('f'),social=soc.astype('f'),direction=direc),area,'axis',37)
p[~mask,:-1]=softmax(l,axis=1)[~mask]*(1-expit(u[~mask,None]))
c=(R[:,None,None]*(d[...,None,:]/1.644854)**2)@R[:,None,None].swapaxes(-1,-2)
preds=list(zip(xy,c[..., [0,0,1],[0,1,1]],p))
assert (a[i,3:5]>0).all()
q=inputs(state(a[[e]*len(i)]),state(a[i]),preds)[0][:,:1]
def rates(q):
    pair,ever=ref(q);pair=pair[:,0];ever=ever[:,0]
    h=1-(1-pair).prod(0);w=1-(1-ever).prod(0)
    return pair,ever,h,w
pair,ever,h,w=rates(q)
idx=int(np.argmax(h))
df=pd.DataFrame(dict(time_s=np.arange(1,76)/25,instant=h,cumulative=w))
for obj,p0,p1 in zip(ids[i],pair,ever):
    df[f'{obj}_instant']=p0;df[f'{obj}_cumulative']=p1
print(df.iloc[[idx,-1]].to_string(index=False))
base=pd.read_csv(pkg/'predict/ranking.csv.gz').query('ds==@ds and r==@r and f==@f and e==@ego').iloc[0]
np.testing.assert_allclose([h.max(),w[-1]],[base.peak,base.w],atol=5.e-7)
q[...,7:11]+=.30
wb=rates(q)[-1]
print('Base instant, cumulative, buffered, F',h.max(),w[-1],wb[-1],.5*(w[-1]+wb[-1]))
df.to_csv(out/'example.csv',index=False)
from replay import m
from shapely.geometry import Polygon
ego0=state(a[[e]])
pose=m.poses(ego0)
road,_=m.road_test(ego0,pose,area)
score=pd.read_csv(pkg/'predict/replay_axis37.csv.gz').query('ds==@ds and r==@r and f==@f and e==@ego').sort_values('action')
assert np.array_equal(score.road,road[0])
score=score.assign(F=.5*(score.w+score.wp),H=.5*(score.h+score.hp))
def body(p,t,w,l):
    offsets=np.array([[-1,-1],[-1,1],[1,1],[1,-1]])
    return Polygon(p+(offsets*[l/2,w/2])@np.array([[np.sin(t),np.cos(t)],[np.cos(t),-np.sin(t)]]))
events=[]
for k in (0,13,17,19):
 for d,delay in enumerate([.7,1.1]):
    first={int(key):None for key in ids[i]}
    off=None
    for g in range(75):
        ego_body=body(pose[0][0,d,k,g],pose[1][0,d,k,g],*a[e,3:5])
        if off is None and not area.covers(ego_body):off=(g+1)/25
        for q,i0 in enumerate(i):
            key=int(ids[i0]); j=i0+g+1;assert ids[j]==key
            if first[key] is None and ego_body.intersects(body(a[j,:2],*a[j,2:5])):first[key]=(g+1)/25
    s=score.iloc[k]
    events.append(dict(action=k,delay=delay,road_both=s.road,first_boundary_exit=off,F=s.F,H=s.H,**{f'first_contact_{key}':x for key,x in first.items()}))
z=pd.DataFrame(events);print(z.to_string(index=False))
assert z.groupby('action').first_boundary_exit.count().to_dict()=={0:0,13:0,17:1,19:0}
assert z.first_contact_555.notna().sum()==2 and z.first_contact_557.notna().sum()==1
assert z[['first_contact_559','first_contact_558','first_contact_560']].isna().all().all()
z.to_csv(out/'example_actions.csv',index=False)
