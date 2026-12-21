"""Dense lane strips joined at OpenDRIVE seams, in native CARLA coordinates."""
from collections import defaultdict
from inventory import road
import numpy as np
from math import sin,cos,radians
for town in ['Town01','Town02','Town10HD_Opt']:
    m=road(town)
    raw=defaultdict(list)
    for p in m.generate_waypoints(.08):
        t=p.transform
        raw[p.road_id,p.lane_id,p.section_id].append((p.s,t.location.x,t.location.y,radians(t.rotation.yaw),p.lane_width))
    out={}
    for k,r in raw.items():
        a=np.array(sorted(r))
        if len(a)<2:continue
        s,x,y,theta,width=a.T
        ux,uy=-np.sin(theta)*width/2,np.cos(theta)*width/2
        poly=np.r_[np.c_[x+ux,y+uy],np.c_[x-ux,y-uy][::-1]]
        out['_'.join(map(str,k))]=poly
    np.savez_compressed(town+'_lanes.npz',**out)
    print(town,len(out))
