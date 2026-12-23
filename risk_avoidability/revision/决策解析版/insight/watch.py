"""Read-only probe of the archived CARLA selector. Compatible with CARLA Python 3.7."""
import numpy as np
from pathlib import Path
import sys,os,time,hashlib,importlib.util
HERE=Path(__file__).resolve().parent
CARLA=HERE.parent/'carla'
sys.path.insert(0,str(CARLA))
src=(CARLA/'planner.py').read_bytes()
assert hashlib.sha256(src).hexdigest()=='90f703e482a4e4fabf5d007fe91d47356d670f8e48b9798bf9dd80241e2039c8'
# The three additions retain local variables; none writes into the planner's arrays.
body=src.decode().replace('        gap=[]','        gap=[]; displayed=[]').replace(
 'gap.append(separation(ego,axis(route,sj)))','neighbor=axis(route,sj); displayed.append(np.broadcast_to(neighbor,(3,42,len(b),3))); gap.append(separation(ego,neighbor))').replace(
 '        if self.primary is None:', '''        self.panel=dict(ego=ego[0],other=np.stack(displayed),risk=risk,actions=np.array(candidates),xy=xy,v=v,accel=observed_a,ts=ts)
        if self.primary is None:''').replace('        if self.target!=dest[winner]:','        self.panel.update(safe=safe)\n        if self.target!=dest[winner]:')
space={}
exec(compile(body,'<selector-with-observer>','exec'),space)
class Observer(space['Selector']):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.epoch=0
        self.started=None
    def decide(self,history):
        info=super().decide(history)
        d=self.panel
        d.update(k=info.get('k',0),primary=info.get('primary',0),step=self.epoch*5)
        for key in ('score','short','per_object','shared','extra','cost','multi'):
            if key in info:d[key]=np.array(info[key])
        self.epoch+=1
        return info
class Live(Observer):
    def decide(self,history):
        if self.started is None:self.started=time.monotonic()
        info=super().decide(history)
        k=self.epoch-1
        path=Path(os.environ.get('LIVE_ROOT','/tmp/pairf-view'))
        path.mkdir(parents=True,exist_ok=True)
        if os.environ.get('PACE','1')=='1':
            time.sleep(max(0.,self.started+k*.25-time.monotonic()))
        with (path/'writing.tmp').open('wb') as f:np.savez(f,**self.panel)
        os.replace(str(path/'writing.tmp'),str(path/'live.npz'))
        if os.environ.get('SAVE_ALL')=='1':
            np.savez_compressed(path/('state%03d.npz'%k),**self.panel)
        return info
if __name__=='__main__':
    os.chdir(str(CARLA))
    import simulate
    simulate.Selector=Live
    simulate.main()
