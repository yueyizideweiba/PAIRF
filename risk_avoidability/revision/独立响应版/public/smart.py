"""Evaluate the author SMART checkpoint as ego, with the same IDM traffic."""
from pathlib import Path
from fast5 import setup
setup()
import json,sys,os,torch,pandas as pd
import audit9
sys.modules['pairs5']=audit9
import public17
from bench4 import make
public17.newenv=make
b=Path(__file__).parent
for fn in sys.argv[1:]:
 for j in pd.read_csv(b/fn).j:
    fn=Path(f'results/{j}_smart_idm.json')
    if fn.exists():continue
    q=public17.trial(j,'smart','idm')
    fn.write_text(json.dumps(q));print(j,q.get('hit'),q.get('goal'),flush=True)
