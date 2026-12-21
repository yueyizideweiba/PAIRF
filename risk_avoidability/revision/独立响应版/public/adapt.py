"""Common forecasts, eligibility, and tie rule. Only the neighbor criterion or lateral veto changes."""
import local27 as base
import inspect
policies=['guard','noP','peak','ego','free','uncapped_noP','uncapped_D','bypass','pairlimit','scaleD','meanD']
def build():
    code=inspect.getsource(base.select27)
    code=code.replace('self.ledger.append({key:', 'self.scope.append([int(self._current_step),0,0,[],0]);self.ledger.append({key:')
    start=code.index(' b=c=d=u=a');end=code.index(' self.ledger.append(result)')
    code=code[:start]+'''
 def pick(criterion,upper=ok):
    return int(np.where(upper,f+cost+criterion,np.inf).argmin()) if active else a
 def veto(i):
    return i if self._off_array[i]==self._off_array[a] else a
 b,c,d=map(pick,(N+P,N,D))
 # Same 0.02 tolerance on positive increments versus r and on direct peak.
 matched_scope=bg*varying[:,None,:]
 incr=np.maximum(0,matched_scope-matched_scope[:,h:h+1,:])
 limit=np.all(incr<=incr[:,a:a+1,:]+.02+1e-9,axis=(0,2))
 dlim=D<=D[a]+.02+1e-9
 pair=pick(D,ok&limit)
 scaled=pick(N+P,ok&dlim)
 mean=pick(matched_scope.max(2).mean(0))
 choices=[veto(b),veto(c),veto(d),a,b,c,d,z,veto(pair),veto(scaled),veto(mean)]
 assert all(ok[v] and f[v]<=f[a]+1e-12 for v in choices if v!=z)
 varied=sorted(set(f"{t[0]}-{t[1]}" for t,r in zip(keys[ne:],varying.any(0)) if r and t is not None))
 self.scope.append([int(self._current_step),count,active,varied,int((N+P-D)[ok].max()>1e-8)])
 result={m:[z,a,k,float(P[k]),float(f[z]-f[k]),alarm,h,count,active,gain,float(D[k]),float(N[k]),float(cost[k]),int(varying15.any()),int((N+P-D)[ok].max()>1e-8),self._current_step] for m,k in zip(policies,choices)}
'''+code[end:]
    code=code.replace('scaled=pick(N+P,ok&dlim)','scaled=pick(D,ok&dlim)')
    code=code.replace('pair=pick(D,ok&limit)','pair=pick(N+P,ok&limit)')
    base.policies=policies
    exec(code,vars(base))
    trial=base.trialcode.replace('commands=[]','commands=[];p.pdm.scope=[];scope=[]').replace('commands.append(p.pdm.ledger[-1])','commands.append(p.pdm.ledger[-1]); scope.append(p.pdm.scope[-1]);assert scope[-1][0]==t').replace("out['close']=close","out['scope']=scope;out['close']=close")
    exec(trial,vars(base))
build()
trial=base.trial
