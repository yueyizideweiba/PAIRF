"""Additional matched sensitivity after detecting an inconsistency between
Hybrid's commanded action and its separate progress mask. No external commands.
The module only changes proposal ranking. Public rows and scores are never read."""
from pathlib import Path
import inspect
import rated17 as template
from rated17 import *
policies=['timed','aligned','remove','ego','average','bypass']
def select18(self,reward,valid):
 if self._proposal_other_is_idm:
    self.first=self.track;self.track={}
    self.q1=decode14.score(self.fore,self.poses);self.poses=[]
    return int(np.argmax(reward))
 n=len(reward)
 z=int(np.argmax(reward)) # same tie break as Hybrid
 if valid.any():self.both+=1
 def original(flag):
    self.ledger.append({key:[z,z,z,0.,0.,flag] for key in policies})
    return z
 if not valid[z]:return original(0)
 pairs=sorted(set(self.first)|set(self.track))
 keys=[a for a in pairs if self.k in a] or [None]
 ne=len(keys);keys+=([a for a in pairs if self.k not in a] or [None])
 series=np.stack([np.stack([a.get(key,np.zeros((n,4))) for key in keys],axis=1) for a in (self.first,self.track)])
 e=series.max(-1)
 F=e[:,:,:ne].max(-1)
 S=np.stack([np.broadcast_to(v,(n,)) for v in (self.q1,decode14.score(self.fore,self.poses))])
 f=(.7*F+.3*S).mean(0)
 mild=(self._off_array==self._off_array[z])&(abs(self._vel_array-self._vel_array[z])<=5.57)
 cost=.04*(reward[z]-reward)
 eligible=valid&(reward>=reward[z]-.7)
 ev=e[:,:,:ne]>=1.
 eligible &= ~(ev&~ev[:,z:z+1,:]).any((0,2)) & (f<=f[z])
 assert eligible[z]
 active=np.ptp(e[:,eligible,ne:],axis=1)>1e-10
 alarm=int(f[z]>.05 or np.any((e[:,z,ne:]>0)&active))
 if not alarm or eligible.sum()==1:return original(alarm)
 result={}
 w=np.ones((1,2))*.5
 for key,mode in [('aligned','res'),('remove','resplain'),('average','plain')]:
    k,r,B,X=rank(f[None],eligible[None],mild[None],cost[None],np.array([z]),e[None],e[None,:,z:z+1,:],w,mode,ne)
    a,b=int(r[0]),int(k[0])
    assert f[b]<=f[a]<=f[z]
    result[key]=[z,a,b,float(X[0,b]),float(f[z]-f[b]),alarm]
    if key=='remove':
        # Same action constraints, same residual term. P is now evaluated over
        # (pair, one-second time bin). With two equiweighted response models
        # the worst-quarter mean equals the larger of the two maxima.
        scope=eligible & (mild if (eligible&mild&(f<=.05)).any() else True)
        ok=scope&~(ev&~ev[:,a:a+1,:]).any((0,2))&(f<=f[a])
        penalty=(series-series[:,z:z+1]).clip(min=0).max((0,2,3))
        candidate=int(np.argmin(np.where(ok,f+cost+B[0]+penalty,np.inf)))
        assert ok[a] and ok[candidate]
        result['timed']=[z,a,candidate,float(penalty[candidate]),float(f[z]-f[candidate]),alarm]
 result['bypass']=[z,a,z,0.,0.,alarm]
 result['ego']=[z,a,a,0.,float(f[z]-f[a]),alarm]
 self.ledger.append(result)
 return result[self.variant][2]
code=inspect.getsource(template.rollout)
code=code[:code.index(' def choose(')]+' choose=select18\n'+code[code.index(' p.observe='):]
assert code.count('np.zeros(self._num_proposals)')==1
code=code.replace('np.zeros(self._num_proposals)','np.zeros((self._num_proposals,4))').replace('a[j]=max(a[j],','a[j,min(t//10,3)]=max(a[j,min(t//10,3)],')
exec(code,globals())
trialcode=inspect.getsource(template.trial)
trialcode=trialcode.replace("out['close']=close","out['close']=close;out['decisions']=[[i,d] for i,d in enumerate(commands) if len({row[2] for row in d.values()})>1]")
exec(trialcode,globals())
if __name__=='__main__':
 from pool17 import run
 run('online18',policies,trial,'e18')

