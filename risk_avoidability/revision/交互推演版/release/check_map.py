"""Verify every tracked CARLA centroid to first impact. Report every miss.
Keep the full 18s outcome even after the 40 m completion line."""
from pathlib import Path
import sys,carla,os,json,tarfile,gzip,csv
from collections import Counter
xodr=Path(os.environ.get('CARLA_ROOT','/opt/carla'))/'CarlaUE4/Content/Carla/Maps/OpenDrive/Town10HD_Opt.xodr'
m=carla.Map('Town10HD_Opt',xodr.read_text())
cache={};outside=[]
for tag in ['demo','panel','repeat','check','revisit','blind']:
 total=0;miss=0
 with tarfile.open(tag+'.tar') as fp:
  for member in fp:
   if not member.name.endswith('.json.gz'):continue
   q=json.loads(gzip.decompress(fp.extractfile(member).read()))
   first=min([z[0] for z in q['collisions']]+[10**10])
   for v in q['log']:
    if v['frame']>first:break
    for i,r in enumerate(v['xyz']):
     k=tuple(r[:3])
     if k not in cache:
      cache[k]=m.get_waypoint(carla.Location(*k),project_to_road=False) is not None
     total+=1
     if not cache[k]:
      miss+=1;outside.append([member.name,i,v['step']/20.,v['pos'][0],*k])
 print(tag,total,miss)
with open('outside.csv','w') as f:
 w=csv.writer(f);w.writerow('scenario vehicle t ego_position x y z'.split());w.writerows(outside)
print(Counter((x[0],x[1]) for x in outside))
print('before completion line',len([x for x in outside if x[3]<40]))
