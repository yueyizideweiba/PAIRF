"""Three-car feedback test on an ideal straight lane, independent of any recording.
Uses the released HighwayEnv IDM controller. Dynamics and command queue below.
"""
import os,sys
from fetch_external import root
sys.path.insert(0,str(root/'env'))
os.environ['PYGAME_HIDE_SUPPORT_PROMPT']='1'
from highway_env.road.road import Road,RoadNetwork
from highway_env.road.lane import StraightLane
from highway_env.vehicle.behavior import IDMVehicle
from unseen import J,ROOT,out
from experiments.solver.path_contact import batch
from experiments.solver.paired_braking import choose
from itertools import product
from types import SimpleNamespace as NS
import pandas as pd,numpy as np

step=.02
length=4.6
def grid():
    return np.array(list(product([18.,28.],[12.,22.,32.],[8.,18.,28.],[0.,3.],[0.,3.],[3.,6.])))

def fleet():
    net=RoadNetwork()
    net.add_lane('A','B',StraightLane([-500,0],[800,0],speed_limit=45))
    road=Road(network=net)
    return [IDMVehicle(road,[0.,0.],speed=20,target_speed=30,enable_lane_change=False) for _ in range(2)]

def follow(pair,x,v,lead_x,lead_v,want):
    rear,front=pair
    rear.position[0]=x;front.position[0]=lead_x
    rear.speed=v;front.speed=lead_v;rear.target_speed=want
    return float(np.clip(rear.acceleration(rear,front),-6,3))

def actions(net,cal,past,live,which,proposal):
    # One independent observation key per rollout. Same id can never belong to two lanes.
    tracks={};cur={};requests=[];states=[]
    for n in live:
        frame=int(n)+20
        for i in range(3):
            key=int(n)*3+i
            tracks[key]={frame+j-19:NS(position=(s[n,i],0.),velocity=(s[n,i+3],0.),yaw=np.pi/2,
                                       dimensions=(1.85,1.5,length),cls='car',track_id=key,
                                       acceleration=(0.,0.),frame=frame+j-19,lane_id='1',valid=True)
                         for j,s in enumerate(past[-20:])}
        cur[frame]={int(n)*3+i:tracks[int(n)*3+i][frame] for i in range(3)}
        for i in (1,2):
            requests.append((frame,int(n)*3+i))
            states.append((cur[frame][int(n)*3],cur[frame][int(n)*3+i]))
    pred=J.predict(net,'highD',tracks,cur,requests,cal)
    result=[]
    for k in range(0,len(requests),160):
        s,t=zip(*states[k:k+160])
        result.append(batch(s,t,[pred[v] for v in requests[k:k+160]]))
    probs=np.concatenate(result).reshape(len(live),2,2,4).transpose(0,2,3,1)
    out=[]
    for p,n in zip(probs,live):
        scores=choose(p)
        a=scores['selected' if which[n]=='hybrid' else which[n]]
        if which[n]=='hybrid':
            # Proactive extension, evaluated separately. Only increase a command if
            # the higher setting still meets the original per-actor limit.
            cap=max(a,int(np.rint(-proposal[n]/2.)))
            a=max(j for j in range(cap+1) if scores['transfer'][j]<=.02)
        out.append(-2.*a)
    return np.array(out)

def simulate(net,cal,delay,lag,poses=None):
    pair=fleet()
    if poses is None:poses=grid()
    k=len(poses)
    speed,gf,gb,df,db,brake=np.tile(poses,(6,1)).T
    count=len(speed)
    kind=np.repeat(['keep','idm','unguarded','selected','discrete','hybrid'],k)
    x=np.stack([np.zeros(count),gf+length,-gb-length],-1)
    v=np.stack([speed,speed-df,speed+db],-1)
    past=[np.hstack([x-v*j*.04,v]) for j in range(19,-1,-1)]
    queue=np.zeros((250,count))
    reaction=np.zeros_like(queue)
    wait=int(round(delay/step));rear_wait=int(round(lag/step))
    accel=np.zeros(count);front=np.zeros(count,bool);back=front.copy()
    stop=np.full(count,np.nan);ever=front.copy()
    records=[]
    for i in range(250):
        active=~(front|back)
        if i%10==0:
            cmd=np.zeros(count)
            for n in np.flatnonzero(active&np.isin(kind,['idm','discrete','hybrid'])):
                cmd[n]=min(0.,follow(pair,x[n,0],v[n,0],x[n,1],v[n,1],speed[n]))
            mask=kind=='discrete'
            cmd[mask]=2.*np.rint(cmd[mask]/2.)
            live=np.flatnonzero(active & np.isin(kind,['selected','unguarded','hybrid']))
            if len(live):cmd[live]=actions(net,cal,past,live,kind,cmd)
            queue[i+wait:i+wait+10]=cmd
        for n in np.flatnonzero(active):
            reaction[i,n]=follow(pair,x[n,2],v[n,2],x[n,0],v[n,0],speed[n]+db[n])
        accel+=np.clip(queue[i]-accel,-20*step,20*step)
        ac=np.stack([accel,-brake*(20<=i<120),reaction[i-rear_wait] if i>=rear_wait else np.zeros(count)],-1)
        vn=np.maximum(v+step*ac,0)
        x[active]+=step*(v[active]+vn[active])/2
        v[active]=vn[active]
        ever |= active&(accel<0)
        front|=active&(x[:,1]-x[:,0]<=length)
        back|=active&(x[:,0]-x[:,2]<=length)
        stop[active&(front|back)]=(i+1)*step
        if i%2==1:past.append(np.hstack([x.copy(),v.copy()]))
        if i%10==9:
            for n in np.flatnonzero(active):
                records.append((n%k,kind[n],delay,lag,(i+1)*step,x[n,1]-x[n,0]-length,x[n,0]-x[n,2]-length,
                                v[n,0],v[n,2],accel[n],ac[n,2]))
    a=pd.DataFrame(dict(case=np.tile(np.arange(k),6),policy=kind,delay=delay,lag=lag,
                  speed=speed,front_gap=gf,rear_gap=gb,closing=df,rear_closing=db,pulse=brake,
                  front=front,rear=back,any_hit=front|back,braked=ever,first=stop))
    return a,pd.DataFrame(records,columns='case policy delay lag t gap_front gap_rear speed rear_speed a rear_a'.split())

def validation_conditions():
    # Independent continuous draws after fixing the hybrid, across all four delay cells.
    return np.random.default_rng(20261215).uniform([15,10,6,0,0,2],[30,36,30,4,4,6],(128,6))

def main():
    net=J.PredictorQTP(str(ROOT/'full_37.pt'))
    net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    results=[];profiles=[]
    extra="--continuous" in sys.argv
    prefix="continuous_" if extra else ""
    for d,r in product((.7,1.1),(0.,.8)):
        a,b=simulate(net,cal,d,r,validation_conditions() if extra else grid())
        results.append(a);profiles.append(b)
        print(d,r,a.groupby('policy')[['front','rear','any_hit','braked']].sum(),flush=True)
    pd.concat(results).to_csv(out/(prefix+'feedback.csv'),index=False)
    pd.concat(profiles).to_csv(out/(prefix+'profiles.csv.gz'),index=False)
if __name__=='__main__':main()
