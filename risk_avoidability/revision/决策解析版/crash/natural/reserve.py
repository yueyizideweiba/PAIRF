"""Additional exploratory check before taking over a human driver's pedals.

Each call receives a single causal observation. An observed driver command is
used only until control transfers to the automated controller.
"""
from dataclasses import replace
import numpy as np
from brake import DT,HORIZON,REPLAN,select

class Authority:
    def __init__(self,state,gate=True,trend=False):
        self.state=state
        self.active=False
        self.gate=gate
        self.trend=trend
        self.free=None
        self.acc=0.

    def __call__(self,obs,mode):
        # state.acc is free of risk/scene labels and updated by the stream.
        if self.free is None:
            self.free=len(obs.pending)
        if self.free>0:
            self.acc=self.state.acc if np.isfinite(self.state.acc) else 0.
        if not self.active and self.gate:
            closing=max(0.,obs.v-obs.front_v)
            gap=obs.gf-.3
            adequate=self.acc<=-2. and closing**2 < -2.*self.acc*gap
            no_closure=gap>HORIZON*closing and obs.front_v>1.
            if adequate or no_closure or obs.front_v>=obs.v:
                return 0.,{},[]
        if self.trend:
            a=min(max(0.,self.acc),2.)
            obs=replace(obs,pending=(a,)*self.free+obs.pending[self.free:])
        b,report,candidates=select(obs,mode)
        self.active=self.active or b>0
        if self.active:
            self.free=max(0,self.free-REPLAN)
        return b,report,candidates

class DriverSensor:
    """Make only the current accelerometer sample accessible to Authority."""
    def __init__(self):
        self.acc=np.nan

class Stream:
    """Do not prefetch rows. The policy only receives the driver's current sample."""
    def __init__(self,df,state):
        self.data=df
        self.state=state
    def __len__(self):
        return len(self.data)
    def itertuples(self):
        for row in self.data.itertuples():
            self.state.acc=row.acc
            yield row
