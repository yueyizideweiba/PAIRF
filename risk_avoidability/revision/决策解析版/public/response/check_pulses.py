"""Retrospective probes of late contacts, not included in planner scores."""
import pandas as pd
import numpy as np
from pathlib import Path
import json
from continued import run
r=Path(__file__).resolve().parent
spec=pd.read_csv(r/'selected.csv')
tasks=[]
for j in spec.j:
 p=Path('results')/f'{j}_locked_idm.json'
 a=json.loads(p.read_text())['ppo']
 for pair,t in a['events'].items():
  if t<=1:continue
  tasks.append((j,pair,t))
print(tasks,flush=True)
data=[]
for j,pair,t in tasks:
 pulses=[(0,4,0,0)]+[(kick,cap,turn,6) for kick in (0,4,8) for cap in (-4,-2,0,2) for turn in (-.03,0,.03)]
 for kick,cap,turn,duration in pulses:
  z=run(j,kick,cap,turn,duration,pair)
  data.append(z)
  if duration==0:assert z['target']==t
 print(j,pair,t,len(data),flush=True)
pd.DataFrame(data).to_csv(r/'pulses.csv',index=False)
