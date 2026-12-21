"""BehaviorBench transfer check. Proposal scoring is given only current sensor history,
network outputs, candidate rollout summaries, and the planner's own scores."""
import inspect
import rated17 as template
from rated17 import *
policies=['matched','without','ego','bypass']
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
 keys=[a for a in pairs if self.k in a] or [None]
 ne=len(keys);keys+=([a for a in pairs if self.k not in a] or [None])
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
 scope=eligible & (mild if (eligible&mild&(f<=.05)).any() else True)
 ok=scope&~(ev&~ev[:,a:a+1,:]).any((0,2))&(f<=f[a])
 if f[a]>.05:ok&=np.arange(n)==a
 assert ok[a] and f[a]<=f[z]
 speed=np.linalg.norm(self.hist[-1][self.k,2:4])
 anchors=valid&(self._off_array==0)
 h=int(np.where(anchors,abs(self._vel_array-speed),np.inf).argmin()) if anchors.any() else z
 bg=e[:,:,ne:]
 act=np.ptp(bg[:,ok],axis=1)>1e-8
 # Drop pairs unaffected by any feasible control, in each branch separately.
 common=np.minimum(bg,bg[:,h:h+1,:])*act[:,None,:]
 N=common.max(-1).mean(0)
 P=np.maximum(0,bg-bg[:,h:h+1,:]).max((0,2))
 active=int(act.any());alarm=int(f[z]>.05 or active)
 count=int(ok.sum());gain=float(P[a]-P[ok].min())
 b=a;c=a
 if active:
    b=int(np.where(ok,f+cost+N+P,np.inf).argmin())
    c=int(np.where(ok,f+cost+N,np.inf).argmin())
 assert ok[b] and ok[c] and f[b]<=f[a] and f[c]<=f[a]
 result={m:[z,a,k,float(P[k]),float(f[z]-f[k]),alarm,h,count,active,gain] for m,k in zip(policies,[b,c,a,z])}
 self.ledger.append(result)
 return result[self.variant][2]
code=inspect.getsource(template.rollout)
code=code[:code.index(' def choose(')]+' choose=select21\n'+code[code.index(' p.observe='):]
exec(code,globals())
trialcode=inspect.getsource(template.trial)
trialcode=trialcode.replace("out['close']=close","out['close']=close;out['decisions']=[[i,d] for i,d in enumerate(commands) if len({row[2] for row in d.values()})>1];out['stats']=[sum(int(test(x['ego'])) for x in commands) for test in [lambda x:x[7]>1,lambda x:x[8],lambda x:x[9]>1e-8,lambda x:x[6]!=x[0]]]")
exec(trialcode,globals())
