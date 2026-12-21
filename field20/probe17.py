import inspect
from fast5 import setup
setup()
import rated17 as r
x=inspect.getsource(r.rollout)
x=x.replace('  self.ledger.append(result)','''  if result[method][2]!=original:
   for a in set((original,z,result[method][2])):
    print('t',self._current_step,a,'v',round(self._vel_array[a],1),'o',self._off_array[a],'f',round(f[a],3),'F',F[:,a].round(3),'S',S[:,a].round(3),'N',e[:,a,ne:].max(-1).round(3),'valid',valid[a],'z',z,'orig',original,flush=True)
  self.ledger.append(result)''')
exec(x,vars(r))
for j,bg in [(7645,'idm'),(5641,'ppo'),(7118,'ppo')]:
 print(j,bg);a=r.trial(j,'paired',bg);print(a['hit'],a['steps'])

