"""Past-speed trend while a warned driver still has longitudinal authority."""
from dataclasses import replace
from brake import select,REPLAN,DT

class DelayTrend:
    def __init__(self):
        self.previous=None
        self.active=False
        self.free=None

    def __call__(self,obs,mode):
        estimate=0. if self.previous is None else min(2.,max(0.,(obs.v-self.previous)/(DT*REPLAN)))
        self.previous=obs.v
        n=len(obs.pending)
        if self.free is None:
            self.free=n
        projected=replace(obs,pending=(estimate,)*self.free+obs.pending[self.free:])
        out=select(projected,mode)
        if self.active or out[0]>0:
            self.active=True
            self.free=max(0,self.free-REPLAN)
        return out
