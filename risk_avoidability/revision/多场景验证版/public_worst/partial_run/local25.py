"""BehaviorBench transfer check. Proposal scoring is given only current sensor history,
network outputs, candidate rollout summaries, and the planner's own scores."""
import inspect
import rated17 as template
from rated17 import *
policies=["matched","without","direct","ego","bypass","worst"]
def select21(self,reward,valid):
 if self._proposal_other_is_idm:
    self.first=self.track;self.track={}
    self.q1=decode14.score(self.fore,self.poses);self.poses=[]
    return int(np.argmax(reward))
 n=len(reward);z=int(np.argmax(reward))
 if valid.any():self.both+=1
 def original(flag):
    self.ledger.append({key:[z,z,z,0.,0.,flag,z,0,0,0] for key in policies})
    return z
 if not valid[z]:return original(0)
 pairs=sorted(set(self.first)|set(self.track))
 keys=[a for a in pairs if self.k in a[:2]] or [None]
 ne=len(keys);keys+=([a for a in pairs if self.k not in a[:2]] or [None])
 e=np.stack([np.stack([a.get(key,np.zeros(n)) for key in keys],axis=1) for a in (self.first,self.track)])
 F=e[:,:,:ne].max(-1)
 S=np.stack([np.broadcast_to(v,(n,)) for v in (self.q1,decode14.score(self.fore,self.poses))])
 f=(.7*F+.3*S).mean(0)
 mild=(self._off_array==self._off_array[z])&(abs(self._vel_array-self._vel_array[z])<=5.57)
 cost=.04*(reward[z]-reward)
 eligible=valid&(reward>=reward[z]-.7)
 ev=e[:,:,:ne]>=1.
 eligible &= ~(ev&~ev[:,z:z+1,:]).any((0,2)) & (f<=f[z])
 assert eligible[z]
 if eligible.sum()==1:return original(int(f[z]>.05))
 w=np.ones((1,2))*.5
 _,r,_,_=rank(f[None],eligible[None],mild[None],cost[None],np.array([z]),e[None],e[None,:,z:z+1,:],w,'solo',ne)
 a=int(r[0])
 scope=eligible  # every viable proposal is tested against the SAME two ego safeguards
 ok=scope&~(ev&~ev[:,a:a+1,:]).any((0,2))&(f<=f[a])
 if f[a]>.05:ok&=np.arange(n)==a
 assert ok[a] and f[a]<=f[z]
 speed=np.linalg.norm(self.hist[-1][self.k,2:4])
 anchors=valid&(self._off_array==0)
 h=int(np.where(anchors,abs(self._vel_array-speed),np.inf).argmin()) if anchors.any() else z
 bg=e[:,:,ne:]
 act=np.ptp(bg[:,ok],axis=1)>1e-8
 # Drop pairs unaffected by any feasible control, in each branch separately.
 # Accumulate separate maxima for each non-overlapping 1 s interval.
 # Treat the individual response hypotheses identically to the previous adapter.
 N=np.zeros(n);P=np.zeros(n);D=np.zeros(n);W=np.zeros(n)
 bins=np.array([(-1 if q is None else q[2]) for q in keys[ne:]])
 for slot in np.unique(bins):
    ix=bins==slot
    local=bg[:,:,ix]*act[:,None,ix]
    hold=local[:,h:h+1,:]
    N+=np.minimum(local,hold).max(-1).mean(0)
    P+=np.maximum(0,local-hold).max((0,2))
    D+=local.max(-1).mean(0)
    W+=local.max((0,2))
 windows=max(1,(min(self.horizon,self.config.episode_length-self._current_step)+9)//10)
 N/=windows;P/=windows;D/=windows;W/=windows
 active=int(act.any());alarm=int(f[z]>.05 or active)
 count=int(ok.sum());gain=float(P[a]-P[ok].min())
 b=c=d=g=a
 if active:
    b=int(np.where(ok,f+cost+N+P,np.inf).argmin())
    c=int(np.where(ok,f+cost+N,np.inf).argmin())
    d=int(np.where(ok,f+cost+D,np.inf).argmin())
    g=int(np.where(ok,f+cost+W,np.inf).argmin())
 assert all(ok[v] and f[v]<=f[a] for v in (b,c,d,g))
 result={m:[z,a,k,float(P[k]),float(f[z]-f[k]),alarm,h,count,active,gain] for m,k in zip(policies,[b,c,d,a,z,g])}
 if scenario==7177: choices.append([self._current_step,ok.tolist(),W.tolist(),N.tolist(),P.tolist(),D.tolist(),f.tolist(),cost.tolist(),b,g])
 self.ledger.append(result)
 return result[self.variant][2]
code=inspect.getsource(template.rollout)
code=code[:code.index(' def choose(')]+' choose=select21\n'+code[code.index(' p.observe='):]
assert code.count('key=(min(i,l),max(i,l))')==1
code=code.replace('key=(min(i,l),max(i,l))','key=(min(i,l),max(i,l),(-1 if self.k in (i,l) else t//10))')
exec(code,globals())
trialcode=inspect.getsource(template.trial)
trialcode=trialcode.replace("out['close']=close","out['close']=close;out['decisions']=[[i,d] for i,d in enumerate(commands) if len({row[2] for row in d.values()})>1];out['stats']=[sum(int(test(x['ego'])) for x in commands) for test in [lambda x:x[7]>1,lambda x:x[8],lambda x:x[9]>1e-8,lambda x:x[6]!=x[0]]]")
exec(trialcode,globals())
