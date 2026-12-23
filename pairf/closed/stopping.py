"""Additional first-response stopping check. No case information is available."""
import sys,json,time
import numpy as np
import following as f
from following import Planner as Base, coord, axis, BASE
class Planner(Base):
    def reserve(self,pos,v):
        merge=super().reserve(pos,v)
        self.min_clear=None
        self.floor=0.
        if self.mode=='late' or self.target or v[0]<2.5:return merge
        # Test one free rolling decision followed by effective deceleration of 4 m/s^2.
        for j,vehicle in enumerate(self.obs[1:],1):
            s,off=coord(self.refs[0],*vehicle[:2])
            gap=s-pos[0]-BASE
            if gap<=0 or abs(off)>1.6 or np.cos(vehicle[2]-axis(self.refs[0],s)[2])<.9:continue
            if self.short_acc[j]>-2.75:continue
            stop=gap+(v[j]**2-v[0]**2)/8-v[0]*(.15+.25)
            if self.min_clear is None or stop<self.min_clear:self.min_clear=float(stop)
            if stop<1.5:
                # Only the keep-lane option is subject to this lower bound.
                rem=max(.1,gap+v[j]**2/8-v[0]*.15-1.5)
                self.floor=max(self.floor,min(5.5,v[0]**2/(2*.78*rem)))
        return max(merge,self.floor)
    def decide(self,history):
        self.obs=history[-1][2]
        self.short_acc=(history[-1][1]-history[-5][1])/.20
        out=super().decide(history)
        out.update(min_clear=self.min_clear,forward_floor=self.floor)
        return out
if __name__=='__main__':
    f.maps=dict(np.load('Town05.npz'))
    f.net,f.area,f.lines,f.tree=f.startup()
    for line in sys.stdin:
        q=json.loads(line)
        if 'init' in q:pl=Planner(**q);out={}
        else:
            t=time.perf_counter()
            out=pl.decide([tuple(map(np.asarray,row)) for row in q['obs']])
            out['compute_ms']=1000*(time.perf_counter()-t)
        print(json.dumps(out,allow_nan=False),flush=True)
