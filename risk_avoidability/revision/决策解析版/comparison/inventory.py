import sys,os
from pathlib import Path
from collections import defaultdict
def road(name):
 import carla
 a=Path(os.environ.get('CARLA_ROOT','/opt/carla'))/('CarlaUE4/Content/Carla/Maps/OpenDrive/'+name+'.xodr')
 return carla.Map(name,a.read_text())
if __name__=='__main__':
 import carla
 for name in sys.argv[1:]:
  print(name)
  m=road(name)
  if name.startswith('Town10'):
   for i in range(118,134):
    p=carla.Location(-48.451,i,0)
    q=m.get_waypoint(p)
    print(p,q.road_id,q.lane_id,q.s,q.lane_width,q.transform.location,p.distance(q.transform.location),m.get_waypoint(p,False) is not None)
   continue
  for a,b in sorted(m.get_topology(),key=lambda t:t[0].road_id):
   u=a.transform.location;v=b.transform.location
   if a.is_junction or u.distance(v)<20:continue
   print(f'{a.road_id}/{a.lane_id} {u.x:.1f},{u.y:.1f},{u.z:.1f}>{v.x:.1f},{v.y:.1f},{v.z:.1f} width {a.lane_width:.1f}')
