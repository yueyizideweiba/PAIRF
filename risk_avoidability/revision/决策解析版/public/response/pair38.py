"""Closed-loop action-level filtering of a frozen proposal policy on BehaviorBench."""
import numpy as np
import audit14, guarded, decode14
from pufferlib.ocean.drive.batch_env import DriveBatch
from rated17 import separate

POLICIES=['pairwise','ego','direct','drop','joint','nominal']
# Action perturbations for the first 0.6 seconds: longitudinal cap (m/s²),
# signed lateral acceleration change (m/s²). A free longitudinal cap leaves
# the reference action untouched. All further commands use policy feedback.
GRID=np.array([(a,b) for b in (0.,-2.,2.) for a in (4.,0.,-2.,-4.,2.)])
K=len(GRID)
N=2*K
H=32

def first_commands(base,v,length,step):
    cmds=base.copy()
    speed=np.maximum(0,v)
    # Brake and steering pulses are released after six simulator steps.
    if step<6:
        cap=np.tile(GRID[:,0],2)
        side=np.tile(GRID[:,1],2)
        mask=cap<=0.
        limited=np.minimum(cmds[:,0]*4,cap)
        cmds[mask,0]=np.maximum(limited,-speed/.1)[mask]/4
        cmds[cap==2.,0]=.5
        mask=side!=0
        lateral=np.clip((np.tan(cmds[:,1])/length)*speed**2+side,-4.,4.)
        steer=np.arctan(lateral*length/np.maximum(speed**2,16.))
        cmds[mask,1]=np.clip(steer[mask],cmds[mask,1]-.22,cmds[mask,1]+.22)
    return np.clip(cmds,-1,1)

def rank(q,own,road,goal,edges,active,progress):
    # End a comparison as soon as its common observation window closes.
    scored=np.stack(list(own.values()) or [np.zeros(N)],axis=-1).reshape(2,K,-1)
    risk=np.maximum(scored.max(-1),road.reshape(2,K))
    score=(.7*risk+.3*q.reshape(2,K)).mean(0)
    # Common cost for all variants. Prefer the nominal policy inside its
    # ego risk budget and reject new contact partners in either response.
    cost=.008*((np.minimum(0,GRID[:,0])/4.)**2+(GRID[:,1]/2.)**2)
    cost+=.002*(GRID[:,0]<4.)+.002*(GRID[:,0]==2.)
    feasible=~(road.reshape(2,K)>road.reshape(2,K)[:,0:1]).any(0)
    feasible&=~((scored>=1.) & (scored[:,:1]<1.)).any((0,2))
    reached=goal.reshape(2,K)
    feasible&=~(reached<reached[:,:1]).any(0)
    # If no contact or road exit is predicted, preserve nominal progress
    # within one metre over the common lookahead.
    gd=progress.reshape(2,K)
    if not np.any(risk[:,0]>=1):
        feasible&=~((gd>gd[:,:1]+1.)&~reached.astype(bool)).any(0)
    tier=np.where(score>.05,2,np.where((GRID[:,0]>=-2.)&(GRID[:,1]==0),0,1))
    allowed=feasible & (tier<=tier[0]) & (score<=score[0]+1e-8)
    assert allowed[0]
    r=0
    if np.any(risk[:,0]>=1) or np.all(risk[:,0]>=.4):
        lowest=tier[allowed].min()
        r=int(np.where(allowed&(tier==lowest),score+cost,np.inf).argmin())
    keep=allowed&(tier<=tier[r])&(score<=score[r]+1e-8)
    keep&=~(scored>np.maximum(.4,scored[:,r:r+1])+1e-8).any((0,2))
    keep&=~(risk>risk[:,r:r+1]+1e-8).any(0)
    keep&=~(road.reshape(2,K)>road.reshape(2,K)[:,r:r+1]).any(0)
    if score[r]>.05:keep&=np.arange(K)==r
    assert keep[r]
    # A distinct common index is one pair at one time in one response.
    shared=np.zeros(K);rise=np.zeros(K);direct=np.zeros(K);pairs=set()
    cell={}
    # Full control feasibility is common to all methods. The decomposition
    # criteria are computed only at matched prediction times and responses.
    if keep.sum()>1:
        watch=keep.copy();watch[1]=True
        visible=active.reshape(-1,2,K)[:,:,watch].all(2)
        for (i,j,t),v in edges.items():
            vals=v.reshape(2,K)
            varies=(np.ptp(vals[:,keep],axis=1)>1e-7)&visible[t]
            if not varies.any():continue
            pairs.add(f'{i}-{j}')
            values=vals[varies]
            for q0 in np.flatnonzero(varies):
                w=vals[q0]
                # Accumulate paired exposure separately for each response/pair.
                # Avoid letting a later low-risk peak erase an earlier hazard.
                acc=cell.setdefault((i,j,int(q0)),np.zeros((4,K)))
                acc[0]+=np.minimum(w,w[1])
                acc[1]+=np.maximum(w-w[1],0.)
                acc[2]=np.maximum(acc[2],np.minimum(w,w[1]))
                acc[3]=np.maximum(acc[3],np.maximum(w-w[1],0.))
            shared=np.maximum(shared,np.minimum(values,values[:,1:2]).max(0))
            rise=np.maximum(rise,np.maximum(0,values-values[:,1:2]).max(0))
            direct=np.maximum(direct,values.max(0))
    # Aggregate pairwise common risk and positive increment over time, then
    # separately take the two worst pair-responses. A direct integral and
    # deletion of its increment use exactly the same entries and horizon.
    if cell:
        x=np.stack(list(cell.values()))[:,:2]/(len(active)-1)
    else:x=np.zeros((1,2,K))
    bmax=x[:,0].max(0);pmax=x[:,1].max(0)
    dmax=x.sum(1).max(0)
    assert np.all(bmax+pmax>=dmax-1e-8)
    assert np.all(shared+rise>=direct-1e-8)
    def pick(criterion):
        return int(np.where(keep,score+cost+criterion,np.inf).argmin()) if pairs else r
    options=dict(joint=pick(shared+rise),drop=pick(bmax),direct=pick(dmax),ego=r,nominal=0,pairwise=pick(bmax+pmax))
    return options,dict(multi=int(keep.sum()),pairs=sorted(pairs),peaks=bool(((shared+rise-direct)[keep]>1e-8).any()),
                        integral_peaks=bool(((bmax+pmax-dmax)[keep]>1e-8).any()),
                        accepted=np.flatnonzero(keep).tolist(),ref=round(float(score[0]),6),actual=round(float(score[r]),6),
                        I={str(i):[round(float(v[i]),7) for v in [bmax,pmax,dmax,score+cost]] for i in set(options.values())},
                        P=round(float(rise[options['joint']]),6),D=round(float(direct[options['joint']]),6))

class Control:
 def __init__(self,env,idx,k,policy,road):
    self.env=env;self.idx=idx;self.k=k;self.p=policy;self.road=road;self.observations=[]
    with separate(4271):
        decode14.net()
        self.sim=DriveBatch.from_env(env,N,ego_agent_idx=idx)
 def plan(self,t,obs,state):
    self.observations=(self.observations+[state])[-9:]
    base=self.p.plan(current_step=t,obs=obs)
    h=min(H,90-t)
    if h<=0:return {m:base for m in POLICIES},dict(multi=1,pairs=[],peaks=False)
    fore=decode14.forecast(self.observations,self.k,self.road)
    sim=self.sim
    ids=sim.ego_indices
    speed=np.full(N,np.linalg.norm(state[self.k,2:4]))
    cmd=np.zeros((N,self.env.num_agents,2),np.float32)
    own={};edges={};poses=[]
    active=np.ones((h+1,N),bool)
    road=np.zeros(N);goal=np.zeros(N)
    snapshot=self.env.create_snapshot()
    self.p.save_lstm_state()
    try:
      with separate(4271+t):
        self.p.restore_lstm_state_broadcast(N)
        sim.restore_snapshot_broadcast(snapshot[0])
        missing=guarded.configure(sim.c_envs,self.k,K,h)
        prev=self.observations[max(0,len(self.observations)-4)]
        vel=(state[:,:2]-prev[:,:2])/(max(1,min(3,len(self.observations)-1))*.1)
        vel[(np.linalg.norm(vel,axis=1)>15)|~np.isfinite(vel).all(1)]=0
        guarded.recover_velocity(sim.c_envs,vel)
        progress=np.zeros(N)
        for l in range(h):
            obs_b=sim.observations[ids]
            raw=self.p.plan(current_step=t+l,obs=obs_b) if l else np.tile(base,(N,1))
            action=first_commands(raw,speed,state[self.k,5],l)
            cmd[:,self.idx]=action
            if not l:apply=action[:K].copy()
            speed+=action[:,0]*.4
            guarded.advance(sim.c_envs)
            _,_,term,trunc=sim.step(cmd.reshape(-1,2))
            now=active[l]
            coll,off,reached,dist,*_=sim.get_decomposed_rewards()
            road[now&(off[ids]<0)]=1.
            goal[now&(reached[ids]>0)]=1.
            progress[now]=dist[ids][now]
            active[l+1]=now&~(term[ids]|trunc[ids]|(reached[ids]>0)|(coll[ids]<0)|(off[ids]<0))
            if l%2:
                pose=audit14.pose(sim.c_envs,self.k)
                pose[~now,3]=1;poses.append(pose)
            for k,i,j,g in audit14.edges(sim.c_envs):
                if not now[k] or g< -2.5:continue
                if self.k in (i,j):d,key=own,(min(i,j),max(i,j))
                else:d,key=edges,(min(i,j),max(i,j),l)
                if key not in d:d[key]=np.zeros(N)
                d[key][k]=max(d[key][k],1. if g>0 else .5*(1+(1+g)/1.5))
            # Include contacts with road users outside the vehicle-pair list.
            ce=now&(coll[ids]<0)
            if ce.any():own.setdefault(('all','all'),np.zeros(N))[ce]=1.
    finally:
        self.p.restore_lstm_state()
        self.env.free_snapshot(snapshot)
    q=np.broadcast_to(decode14.score(fore,poses),(N,))
    options,log=rank(q,own,road,goal,edges,active,progress)
    log.update(no_route=missing,options=options)
    assert np.array_equal(apply[0],base)
    return {m:apply[i] for m,i in options.items()},log
 def close(self):self.sim.close()
