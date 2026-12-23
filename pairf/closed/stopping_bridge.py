"""CARLA 0.9.15 / Python 3.7 side of the one-way observation interface."""
import json,os,subprocess,atexit
from pathlib import Path
from planner import Selector as Steering
proc=None
def send(q):
    global proc
    if proc is None:
        proc=subprocess.Popen([os.environ['PAIR_PYTHON'],'-B','compact.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,universal_newlines=True,bufsize=1)
        atexit.register(proc.stdin.close)
    proc.stdin.write(json.dumps(q)+'\n');proc.stdin.flush()
    line=proc.stdout.readline()
    if not line:raise RuntimeError('inference process terminated')
    return json.loads(line)
class Selector(Steering):
    def __init__(self,refs,mode,targets,cruise,names):
        super().__init__(refs,mode,targets,cruise)
        send(dict(init=names,mode=mode,targets=targets,cruise=cruise))
    def decide(self,history):
        # Only observed positions, speeds, headings, velocity and current lane coordinates.
        ans=send(dict(obs=[[p.tolist(),v.tolist(),xy.tolist(),vel.tolist()] for p,v,xy,vel in history[-17:]]))
        for k,t in ans.pop('controller').items():setattr(self,k,t)
        return ans
