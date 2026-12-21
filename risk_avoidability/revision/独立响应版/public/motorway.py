"""Find adjacent convergent freeway ramps even when the map lacks predecessor/successor IDs."""
from screen import *
w=pd.read_csv(B/'waymo_pool.csv')
pool=w[(w.speed>5)&(w.moving>=2)&~w.selected&~w.past&~w.random&~w.j.isin(pd.read_csv(B/'role_cases.csv').parent)]
records=[]
for q in pool.itertuples():
 a=orjson.loads(gzip.decompress(opener(q.j).read_bytes()))
 lane=[row for row in a['roads'] if row['type']=='lane' and row['map_element_id']!=3 and len(row['geometry'])>5]
 freeway=sum(int(row['map_element_id']==1) for row in lane)
 if not freeway:continue
 heading=a['objects'][q.ego]['heading'][0];c,s=cos(heading),sin(heading)
 axes=np.array([[c,-s],[s,c]])
 xy=np.array([q.x,q.y])
 highways=np.vstack([np.array([(t['x'],t['y']) for t in row['geometry']])-xy for row in lane if row['map_element_id']==1])
 distance=np.linalg.norm(highways,axis=1).min()
 score=0;i=-1
 for row in lane:
    line=(np.array([(t['x'],t['y']) for t in row['geometry']])-xy)@axes
    p=line[(line[:,0]>-40)&(line[:,0]<110)&(abs(line[:,1])<32)]
    if len(p)<6:continue
    if p[-1,0]-p[0,0]<20:continue
    angle=abs(np.arctan2(*((p[-1]-p[-5])[::-1])))
    if angle>.35:continue
    gap=abs(p[0,1])-abs(p[-1,1])
    if abs(p[-1,1])<8 and gap>score:score=gap;i=row['id']
 records.append(dict(j=q.j,scenario=q.scenario,ego=q.ego,freeway=freeway,score=score,speed=q.speed,lane=i,dist=distance,disjoint=q.disjoint))
x=pd.DataFrame(records)
x['candidate']=(x.score>3)&(x.dist<40)
x.to_csv(B/'motorway.csv',index=False)
print(len(x),sum(x.candidate))
print(x[x.candidate].round(1).to_string(index=False))
