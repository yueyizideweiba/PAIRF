"""Deterministic memoization across ablations. Prefix, all states and proposal identifiers must match.
Only proposal calculations are cached. The ego and background always run every step on the real benchmark.
"""
from fast5 import setup
setup()
from pathlib import Path
code=Path(__file__).with_name('final15.py').read_text()
memo={}
def lookup(j,bg):
 if (j,bg) not in memo:
    memo.clear()
    memo[j,bg]={}
 return memo[j,bg]
code=code.replace('  self.fore=decode14.forecast(self.hist,k,self.road)','''  node=self.nodestep.setdefault(self.hist[-1].tobytes(),{})
  self.lastnode=node
  if "result" in node:
   assert not apply_result and not extract_trajectories
   options,q,both,values=node["result"]
   self.ledger.append(options);self.Q+=q;self.both+=both
   for key,val in values.items():setattr(self,key,val)
   idx=options[self.variant][2];self._last_best_idx=idx
   self.last_best_vel=np.array([self._vel_array[idx]],dtype=np.float32)
   self.last_best_off=np.array([self._off_array[idx]],dtype=np.float32)
   return
  init=self.both
  self.fore=decode14.forecast(self.hist,k,self.road)''')
code=code.replace('  evaluate(self,snapshot_handle,extract_trajectories,apply_result)','''  evaluate(self,snapshot_handle,extract_trajectories,apply_result)
  values={k:getattr(self,k) for k in ["last_num_viable_proposals","last_num_collision_unsafe","last_num_goal_stuck","last_best_score"]}
  node["result"]=(self.ledger[-1],int(self.fore is not None),self.both-init,values)''')
code=code.replace('  commands=[]','  commands=[];p.pdm.nodestep=lookup(j,bg)').replace('   np.testing.assert_array_equal','''   idx0=p.pdm.ledger[-1][method][2] if p._using_pdm else -1
   p.pdm.nodestep=p.pdm.lastnode.setdefault((idx0,final[idx].tobytes()),{})
   np.testing.assert_array_equal''')
exec(compile(code,'paired15','exec'))
