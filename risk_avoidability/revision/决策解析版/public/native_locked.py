"""Run author planners with common real-world IDM parameters in all conditions."""
from pathlib import Path
import sys, json, fcntl, os, time
import pandas as pd
from fast5 import setup
setup()
import audit9
sys.modules['pairs5']=audit9
import public17
from pufferlib.ocean.drive import binding
from bench4 import make

def create(m,bg):
    p=(make if m=='smart' else original)(m,bg)
    factory=p.ego_planner_factory
    def wrap(env,*args,**kwargs):
        r=factory(env,*args,**kwargs)
        # PDM constructor changes the shared IDM settings in the main world.
        # Restore the exact original *traffic* params prior to the first step.
        if bg=='idm':binding.vec_set_idm_params(env.c_envs,1.,1.5,1.,3.)
        return r
    p.ego_planner_factory=wrap
    return p

original=public17.newenv
public17.newenv=create
root=Path(__file__).parent
for j in pd.read_csv(root/os.getenv('LIST','test.csv')).j:
 for bg in sys.argv[1:]:
  f=Path('results')/f'{j}_locked_{bg}.json'
  if f.exists():continue
  with f.with_suffix('.lock').open('w') as lock:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   if f.exists():continue
   t=time.monotonic()
   rows={}
   for m in ['hybrid','pdm','beam','ppo'] if bg=='idm' else ['hybrid','ppo','pdm']:
      row=public17.trial(j,m,bg)
      rows[m]=row
      if 'hit' not in row:break
   f.with_suffix('.tmp').write_text(json.dumps(rows))
   f.with_suffix('.tmp').replace(f)
   print(j,bg,len(rows),round(time.monotonic()-t,1),flush=True)
