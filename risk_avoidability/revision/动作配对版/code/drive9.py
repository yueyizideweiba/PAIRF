"""PAIRF as an ego policy in BehaviorBench. No Hybrid handoff or PDM reward maximization.
All candidate-dependent background responses run in scratch DriveBatch environments.
"""
from public5 import newenv
from bench4 import *
from policy9 import choose
import reader, audit9, ctypes
from pufferlib.ocean.drive import binding
from pufferlib.ocean.drive.batch_env import DriveBatch

class Ego:
    def __init__(self,env,idx,k,fallback,method):
        self.env=env;self.idx=idx;self.k=k;self.fallback=fallback;self.method=method
        self.vel=np.repeat(np.array([1.,.8,.6,.4,.2],np.float32)*np.float32(100/3.6),3)
        self.off=np.tile(np.array([0,-1,1],np.float32),5)
        self.b=DriveBatch.from_env(env,len(self.off),ego_agent_idx=idx)
        self.others=[u for u in range(env.num_agents) if u!=idx]
        self.null=np.zeros_like(self.b.actions)
        self.log=[]
        self.chosen=None
    def project(self,snapshot,steps,mode):
        b=self.b;n=len(self.vel);ii=b.ego_indices
        assert b.c_envs!=self.env.c_envs
        b.restore_snapshot_broadcast(snapshot)
        binding.vec_set_idm_proposals(b.c_envs,self.idx,self.vel,self.off)
        if self.others:binding.vec_set_movement_mode(b.c_envs,self.others,mode)
        initial=b.goal_distances[ii].copy()
        goal=initial.copy();depart=np.zeros(n,bool);done=np.zeros(n,bool)
        status=np.zeros(n,bool);lane=np.zeros(n)
        edges={};speed=[audit9.speeds(b.c_envs)];ends=np.full(n,steps)
        for j in range(steps):
            obs,rs,term,trunc=b.step(self.null)
            live=~done
            for a,i,l,g in audit9.edges(b.c_envs):
                if done[a]:continue
                key=min(i,l),max(i,l)
                if key not in edges:edges[key]=np.zeros(n)
                edges[key][a]=max(g,edges[key][a])
            speed.append(audit9.speeds(b.c_envs))
            depart |= live & (b.offroad_rewards[ii]<0)
            status |= live & (b.collision_rewards[ii]<0)
            goal[live]=b.goal_distances[ii][live]
            lane+=np.where(live,np.abs(b.lane_distances[ii]),0.)
            done |= term[ii] |trunc[ii]
            ends[live&done]=j+1
            if done.all():break
        return edges,initial-goal,lane/ends,depart,status,np.stack(speed),ends
    def measure(self,res,ref):
        edges,progress,lane,road,hit,v,last=res
        J=hit.astype(float);H=np.zeros_like(J);G=np.zeros_like(J);P=np.zeros_like(J)
        for key,g in edges.items():
            if self.k in key:J=np.maximum(J,g);H=np.maximum(H,g-g[ref])
            else:G=np.maximum(G,g);P=np.maximum(P,g-g[ref])
        loss=np.where((v[1:]>=0)&(v[:-1]>=0),np.maximum(0,v[:-1]-v[1:]),0.)
        loss[:,:,self.idx]=0
        t=np.minimum(last,last[ref])
        diff=(loss-loss[:,ref:ref+1])*(np.arange(len(loss))[:,None,None]<t[None,:,None])
        return J,H,G,P,np.clip(diff.sum(0).max(1)/6,0,1)
    def plan(self,current_step,obs,extract_trajectories=False):
        back=self.fallback.plan(current_step=current_step,obs=obs)
        # Refresh the policy at 5 Hz, keeping the selected ego command in the interval.
        if current_step%2==0 or self.chosen is None:
            ss=self.env.create_snapshot()
            try:
                duration=min(40,91-current_step)
                one=self.project(ss[0],duration,1)
                two=self.project(ss[0],duration,0)
            finally:self.env.free_snapshot(ss)
            valid=~one[3] & (one[1]>0)
            if not valid.any() or (one[4]|~valid).all():
                self.chosen=None
                self.log.append([current_step,-1,-1,-1]);binding.vec_set_movement_mode(self.env.c_envs,[self.idx],0)
                return back
            # Centerline preferred, then normalized progress and lane adherence.
            route=(one[1].max()-one[1])/max(1,np.ptp(one[1]))+.25*one[2]+.10*abs(self.off)
            ref=np.where(valid,route,np.inf).argmin()
            a,h,g,p,b=self.measure(one,ref);c,d,u,q,r=self.measure(two,ref)
            mild=(abs(self.vel-self.vel[ref])<=5.57)&(self.off==self.off[ref])
            valid &= ~one[4]
            fields=[.7*a+.3*c,.7*h+.3*d,g,p,u,q,.7*b+.3*r,valid,mild,.02*route]
            k,direct=choose(*[s[None] for s in fields],np.array([ref]),self.method)
            self.chosen=int(k[0])
            self.log.append([current_step,int(ref),int(direct[0]),self.chosen])
        j=self.chosen
        binding.vec_set_idm_proposals(self.env.c_envs,self.idx,self.vel[j:j+1],self.off[j:j+1])
        return np.zeros(2,np.float32)

def trial(j,method,bg):
    seed=4872+j
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);ctypes.CDLL(None).srand(seed)
    x=newenv('ppo',bg);a=json.load(gzip.open(f'raw/{j:03d}.json.gz'));k=a['metadata']['sdc_track_index']
    out=dict(j=j,scenario=a['scenario_id'],method=method,bg=bg,ego=k)
    env=x._create_env(j,k);p=None
    if env is None:return out
    try:
        obs,_=env.reset();ids=env.get_state()[0]['active_agent_indices']
        if k not in ids:return out
        idx=ids.index(k);n=env.num_agents
        state=np.asarray(reader.read(env.c_envs))
        assert state[k,8]==a['objects'][k]['id']
        ac=x.config.action_config;other=x.other_planner_factory(env,ac,idx) if n>1 else None
        fallback=x.ego_planner_factory(env,ac,other,idx)
        p=Ego(env,idx,k,fallback,method)
        mask=np.arange(n)!=idx;ev={};checks=0
        for t in range(91):
            final=np.zeros((n,2),dtype='f')
            before=np.asarray(reader.read(env.c_envs))
            final[idx]=p.plan(t,obs[idx])
            after=np.asarray(reader.read(env.c_envs))
            np.testing.assert_array_equal(after,before);checks+=1
            if other:final[mask]=other.plan(current_step=t,obs=obs[mask])
            obs,r,d,tr,ii=env.step(final)
            for _,i,l,g in audit9.edges(env.c_envs):
                if g==1 and i!=k and l!=k:ev.setdefault(f'{min(i,l)}-{max(i,l)}',t+1)
            z=env.get_agent_log(idx)
            if d[idx] or tr[idx] or z['goals_reached_this_episode']>0:break
        log=np.array(p.log)
        out.update(n=n,steps=t+1,v0=float(np.linalg.norm(state[k,2:4])),hit=int(z['collision_rate']>0),road=int(z['offroad_rate']>0),goal=int(z['completion_rate']>0),events=ev,checks=checks,used=int((log[:,1]>=0).sum()),changed=int((log[:,1]!=log[:,3]).sum()),delta=int((log[:,2]!=log[:,3]).sum()),commands=p.log)
        return out
    finally:
        if p is not None:p.b.close()
        env.close()
