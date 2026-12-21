from inventory import road
for name,ids in [('Town01',[19,18,17,12,4,24]),('Town02',[1,0,4,12]),('Town10HD_Opt',[13])]:
 m=road(name)
 print(name)
 for a,b in m.get_topology():
  if a.is_junction or a.road_id not in ids:continue
  def tid(q): return f'{q.road_id}/{q.lane_id}'
  for c in b.next(1.):
   if not c.is_junction:continue
   lines={tid(y):y for y,z in m.get_topology() if y.road_id==c.road_id}
   for u,v in m.get_topology():
    if tid(u)!=tid(c):continue
    for d in v.next(1.):
     print(tid(a),tid(c),tid(d),str(c.transform.location)[:35])
