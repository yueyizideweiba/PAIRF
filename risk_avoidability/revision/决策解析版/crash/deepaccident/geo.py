import sys,os
from pathlib import Path
from collections import defaultdict
import numpy as np
from math import radians
import carla
# CARLA 0.9.15 OpenDRIVE geometry, x forward, y to the right
def build(name,root):
 p=root/'CarlaUE4/Content/Carla/Maps/OpenDrive'/(name+'.xodr')
 r=carla.Map(name,p.read_text())
 segments=defaultdict(list)
 for w in r.generate_waypoints(.08):
  if w.lane_type!=carla.LaneType.Driving:continue
  t=w.transform
  segments[w.road_id,w.lane_id,w.section_id].append((w.s,t.location.x,t.location.y,t.location.z,radians(t.rotation.yaw),w.lane_width))
 out={'_'.join(map(str,k)):np.asarray(sorted(v)) for k,v in segments.items() if len(v)>1}
 np.savez_compressed('geo/'+name+'.npz',**out)
 print(name,len(out),flush=True)
if __name__=='__main__':
 Path('geo').mkdir(exist_ok=True)
 for m in ['Town01','Town02','Town03','Town04','Town05','Town07','Town10HD']:
  build(m,Path(os.environ.get('CARLA_ROOT','/opt/carla')))
