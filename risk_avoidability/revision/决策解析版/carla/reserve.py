"""Stopping-space extension applied only before a lateral commitment.

This wrapper uses route geometry, observed velocities and estimated achievable
braking. It sees neither the onset of the stimulus nor the road-user script.
"""
from planner import Selector as Basic
from layout import axis,coord
from traffic import BASE
import numpy as np

class Selector(Basic):
    def decide(self,history):
        pos,v,xy,_=history[-1]
        result=super().decide(history)
        if self.target or self.mode=='normal' or v[0]<2.5:return result
        p=pos[0]
        # Approaching traffic that will enter our lane within 1.5 s.
        # The target position compares arc length on the ego path, accounting
        # for its different origin and the other lane's approach angle.
        brake,margin,index=self.brake,1e6,-1
        t=np.arange(0.,1.51,.25)
        for j,route in enumerate(self.refs[1:],1):
            if self.refs[0] is route:continue
            if np.linalg.norm(xy[0,:2]-xy[j,:2])>55:continue
            walk=axis(route,pos[j]+v[j]*t)
            si,off=coord(self.refs[0],*walk[0,:2])
            # Only genuinely converging lanes require an additional reserve.
            ahead,lat=coord(self.refs[0],*walk[-1,:2])
            if abs(lat)>1.1 or (abs(lat)>abs(off)+.3) or ahead-p>55:continue
            if np.cos(walk[-1,2]-axis(self.refs[0],ahead)[2])<.94:continue
            # Accept straight followers only if their observed vehicle is
            # closing ahead. Curvilinear progress is evaluated at entry time.
            same=abs(off)<1.3 and np.cos(walk[0,2]-axis(self.refs[0],si)[2])>.95
            if same:continue
            s0=ahead-v[j]*t[-1]
            if s0-p<BASE-.5:continue
            # Relative free space after both vehicles reach a standstill.
            # Bound inferred deceleration from the CARLA vehicle class.
            gap=s0-p-BASE
            decel=4.
            terminal=gap+v[j]**2/(2*decel)-v[0]*.55-v[0]**2/(2*decel)
            if terminal<margin:
                margin=terminal;index=j
        if margin<1.5:
            # Match speed smoothly while stopping slack is negative.
            request=np.clip(.55*(1.5-margin),1.5,5.5)
            if request>brake:
                self.brake=float(request)
                if result:result['brake']=self.brake
        self.aux=dict(gap=margin,vehicle=index,pre=brake,post=self.brake)
        return result
