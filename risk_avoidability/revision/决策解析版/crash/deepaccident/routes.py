"""Extract the actual OpenDRIVE lane marking types, excluding unmarked boundaries."""
import os
import numpy as np
from pathlib import Path
import carla
from collections import defaultdict
from math import radians,sin,cos
for town in ['Town10HD','Town01','Town03','Town04','Town05','Town07']:
    root=Path(os.environ.get('CARLA_ROOT','/opt/carla'))
    xodr=root/'CarlaUE4/Content/Carla/Maps/OpenDrive'/(town+'.xodr')
    world=carla.Map(town,xodr.read_text())
    pieces=defaultdict(list)
    for w in world.generate_waypoints(.13):
        if w.lane_type!=carla.LaneType.Driving or w.is_junction:continue
        p=w.transform
        a=radians(p.rotation.yaw)
        for side,mark in [(-1,w.left_lane_marking),(1,w.right_lane_marking)]:
            if not mark or str(mark.type) not in ('Broken','Solid','SolidSolid','SolidBroken','BrokenSolid','BrokenBroken'):continue
            dx=.5*w.lane_width*side
            pieces[(w.road_id,w.lane_id,w.section_id,side,str(mark.type),str(mark.color))].append((w.s,p.location.x-dx*sin(a),p.location.y+dx*cos(a),p.location.z,mark.width))
    pieces={'_'.join(map(str,k)):np.asarray(sorted(v)) for k,v in pieces.items() if len(v)>1}
    np.savez_compressed('geo/'+town+'_lines.npz',**pieces)
    print(town,len(pieces),flush=True)
