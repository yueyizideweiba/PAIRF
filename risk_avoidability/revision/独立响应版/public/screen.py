"""Pre-decision map and first-frame screen. No recorded future or trial outcomes are read."""
from geometry import *
import pandas as pd
from math import cos,sin
from scipy.spatial import cKDTree
import networkx as nx
B=Path(__file__).parent
def route(lanes,axes,ego):
    """Infer geometrically possible left turns, crossings, convergences and circulating lane loops."""
    ll=[];gg=nx.DiGraph()
    for raw in lanes:
        l=np.array(raw)-ego
        if abs(l[:,2]).min()>3 or np.square(l[:,:2]).sum(1).min()>65**2:continue
        xy=l[:,:2]@axes
        x,y=xy.T
        dd=(x**2+y**2)
        if len(xy)<4 or np.linalg.norm(xy[-1]-xy[0])<.5:continue
        start=xy[3]-xy[0];end=xy[-1]-xy[-4]
        args=np.arctan2([start[1],end[1]],[start[0],end[0]])
        idx=(dd<48**2)&(x>-6)&(abs(y)<6)
        ll.append((xy,args,idx))
        gg.add_edge(tuple(np.round(xy[0],0)),tuple(np.round(xy[-1],0)),p=xy)
    left=cross=merge=loop=False
    for xy,args,idx in ll:
        if not idx.any():continue
        h0,h1=args
        if abs(h0)<.65 and .8<h1<2.5 and xy[-1,1]>5 and abs(xy[0,1])<6:left=True
        if abs(sin(h0))>.7 and abs(sin(h1))>.7 and xy[:,1].min()<-2 and xy[:,1].max()>2:cross=True
        if abs(h0)<1.0 and abs(h1)<.42 and abs(xy[-1,1])<4 and abs(xy[0,1])>abs(xy[-1,1])+2:merge=True
    # A circulating lane needs a multi-segment cycle, continuous driving direction and small radius.
    for comp in nx.strongly_connected_components(gg):
        if not 3<=len(comp)<=24:continue
        for candidate in nx.simple_cycles(gg.subgraph(comp)):
            if len(candidate)<3:continue
            xy=np.vstack([gg[u][v]['p'] for u,v in zip(candidate,candidate[1:]+candidate[:1])])
            center=(xy.max(0)+xy.min(0))*.5
            radii=np.linalg.norm(xy-center,axis=1)
            if 4<radii.mean()<40 and radii.std()<.13*radii.mean() and radii.min()>2 and np.linalg.norm(center)<55:
                seg=np.diff(xy,axis=0);seg=seg[np.linalg.norm(seg,axis=1)>.15]
                angle=np.diff(np.unwrap(np.arctan2(seg[:,1],seg[:,0])))
                if np.max(abs(angle))<.7 and angle.sum()>5:loop=True
    return int(left),int(cross),int(merge),int(loop)
def screen(j):
    raw=gzip.decompress(opener(j).read_bytes());a=orjson.loads(raw);r=features(j,raw,a)
    k=a['metadata']['sdc_track_index'];obj=a['objects'];e=obj[k];angle=e['heading'][0]
    axes=np.array([[cos(angle),-sin(angle)],[sin(angle),cos(angle)]])
    def state(q):
        p=q['position'][0];v=q['velocity'][0];return [p['x'],p['y'],p['z'],v['x'],v['y'],q['length']]
    z=np.array([state(q) for q in obj])
    X,Y=((z[:,:2]-z[k,:2])@axes).T;U,V=(z[:,3:5]@axes).T
    H=np.hypot(U,V);az=np.arctan2(V,U)
    good=np.array([q['type']=='vehicle' and q['valid'][0] for q in obj],bool)&(np.abs(z[:,2]-z[k,2])<2.5)&(np.hypot(X,Y)<65)
    active=good&(H>.8)&(np.arange(len(H))!=k);moving=int(active.sum())
    r.update(ego=k,valid=int(good[k]),speed=H[k],moving=moving)
    if not good[k] or H[k]<.5 or moving<2:return r
    left,cr,mg,circle=route(lanes(a),axes,z[k,:3]);r.update(left=left,cr=cr,mg=mg,circle=circle)
    near=active&(abs(az)<.35)&(X<-2)&(X>-45)&(abs(Y)<2.65)
    follower=int(np.argmax(np.where(near,X,-np.inf))) if near.any() else -1
    gap=-(X[follower]+.5*(z[k,5]+z[follower,5])) if follower>=0 else 100.
    chain=0;head=100.;diff=0;folltime=100.
    if follower>=0 and gap>.1:
        u=U[follower];head=gap/u
        tail=near&(X<X[follower]-3.5)&(abs(Y-Y[follower])<2.65)
        chain=int(tail.any())
        # At 0.6 s, recompute the immediate follower's acceleration for coast and a short -3 m/s² pulse.
        for delay in (.6,1.0):
            def reaction(b):
                t=delay;speed=max(U[k]+b*t,0)
                g=gap+(.5*(U[k]+speed)-u)*t
                desired=2+max(0,1.4*u+(u-speed)*u/(2*np.sqrt(2*3)))
                return np.clip(2*(1-(u/29)**4-(desired/max(.1,g))**2),-6,2)
            diff=max(diff,float(abs(reaction(-3)-reaction(0))))
    # Arrival times at the ego axis and at the approximate left-turn crossing.
    t=-Y/np.where(abs(V)>.01,V,1)
    xf=X+t*U;e_t=xf/max(.8,U[k])
    fcross=active&(abs(np.sin(az))>.58)&(t>.3)&(t<=6)&(e_t>.1)&(e_t<6)&(abs(t-e_t)<2.5)
    tcpa=-((U-U[k])*X+V*Y)/np.maximum((U-U[k])**2+V**2,.01)
    dcpa=np.hypot(X+tcpa*(U-U[k]),Y+tcpa*V)
    converge=active&(abs(az)<.75)&(abs(Y)>2.1)&(Y*V<0)&(dcpa<6)&(tcpa>.4)&(tcpa<6)
    opposing=active&(abs(az)>2.36)&(X>4)&(Y>0)&(Y<17)&(X/np.maximum(.5,U[k]-U)<6)
    kind='other';dt=100.
    if circle:kind='loop'
    elif left and opposing.any():kind='left';dt=float(np.min(X[opposing]/(U[k]-U[opposing])))
    elif cr and fcross.any():kind='cross';dt=float(abs(t-e_t)[fcross].min())
    elif mg and converge.any():kind='merge';dt=float(dcpa[converge].min())
    elif head<3 and diff>.1 and chain:kind='chain';dt=head
    r.update(kind=kind,dt=dt,chain=chain,headway=head,follower=follower,delta=diff,opposing=int(opposing.sum()),crossing=int(fcross.sum()),converge=int(converge.sum()))
    return r

if __name__=='__main__':
 slot,n=map(int,sys.argv[1:])
 with open(f'screen{slot}.jsonl','wb') as f:
    for j in range(9386+slot,11946,n):
        while not opener(j).exists():time.sleep(.8)
        f.write(orjson.dumps(screen(j),option=orjson.OPT_SERIALIZE_NUMPY)+b'\n')
        if j%100<n: print(j,flush=True)
