"""Screen the actual lane-following candidates, sharing the offline friction-circle test."""
from pathlib import Path
import sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'physics'))
from capability import Demand
from layout import axis
def check_limits(p,v,origin,length,initial,target,b,ref,mode):
    mu=.40 if mode=='low' else .72
    # Evaluate the Frenet lateral acceleration on the two sides of the steering ramp.
    t=np.linspace(0,4.2,85)[:,None]
    be=np.minimum(4.25,.78*b); h=np.minimum(np.maximum(0,t-.15),v/np.maximum(.001,be))
    s=p+v*(np.minimum(t,.15)+h)-.5*be*h*h
    speed=np.maximum(0,v-be*h)
    f=(s-origin)/length
    q=np.clip(f,0.,1.)
    dy=(target-initial)*6*q*(1-q)/length
    ddy=(target-initial)*6*(1-2*q)*((f>=0)&(f<=1))/length**2
    # Heading change of the reference line in a centred 2 m interval.
    kap=(axis(ref,s+1)[...,2]-axis(ref,s-1)[...,2])/2
    lat=np.abs((kap+ddy/(1+dy*dy))*speed**2)
    long=np.where((t>=.15)&(speed>0),b,0.)
    def top(a):return a.max(0)[None,None]
    d=Demand(top(long),top(lat),top(np.hypot(long,lat)))
    ok,eta=d.screen(mu=mu)
    return ok[0],eta[0],top(lat)[0,0]
