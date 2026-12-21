"""Replay the two verified 7839 rollouts on one shared projection of the original vector map."""
import os,json,gzip,subprocess,sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import shapely as sh
from shapely.ops import unary_union,polygonize
from media21 import car,txt,dark,rust,sea,paper,media,gold
V=Path(__file__).resolve().parent
maps=Path(os.getenv('PUB_RAW','/dev/shm/pub21/raw'))
raw=json.load(gzip.open(maps/'7839.json.gz'))
assert raw['scenario_id']=='36a5c135ea74afb4'
x,y=[np.load(V/f'study/x21pub/traces/7839_ppo_{m}.npz') for m in ['without','matched']]
k=int(x['ego']);off=x['off']
assert np.array_equal(off,y['off']) and y['ego']==k and k==30
commands=json.loads(str(y['commands']))
assert [i for i,c in enumerate(commands) if c and c['matched'][2]!=c['without'][2]][0]==16
tracks=np.stack([f['trace'][:83] for f in [x,y]])
assert (tracks[:,:,k,10]==0).all() and (tracks[:,:,k,8]==3397).all()
assert np.array_equal(tracks[0,:17],tracks[1,:17])
for i,h in enumerate(tracks[0,0]):
 if h[10] or h[0]<-9000:continue
 ob=raw['objects'][i];p=ob['position'][0]
 assert ob['id']==h[8] and np.linalg.norm(h[:2]+off-[p['x'],p['y']])<.01
vel=np.linalg.norm(tracks[:,:,k,2:4],axis=-1)
distance=np.linalg.norm(tracks[0,:,k,:2]-tracks[1,:,k,:2],axis=-1)
assert abs(distance.max()-8.72868)<1e-4
angle=np.arctan2(-.854,-.52)
u=np.array([np.cos(angle),np.sin(angle)])
basis=np.stack([u,[-u[1],u[0]]],axis=1)
xy=tracks[:,:,:,:2]@basis
scale=13; span=1248; height=276
def proj(pt):
 return (pt+[150,78])*[scale,-scale]+[0,scale*85]
def points(z):return [tuple(q) for q in np.rint(proj(z)).astype(int)]
canvas=Image.new('RGB',(scale*294,scale*85),'#53616a');d=ImageDraw.Draw(canvas)
bb=sh.box(-150,-78,144,7)
features=[];lanes=[];edges=[bb.boundary]
for road in raw['roads']:
 p=np.array([[j['x'],j['y'],j['z']] for j in road['geometry']])
 if len(p)<2 or abs(np.median(p[:,2])-65.5)>4:continue
 p=(p[:,:2]-off)@basis
 ln=sh.LineString(p).intersection(bb)
 if ln.is_empty: continue
 ty=road['type'];q=road['map_element_id']
 features.append((ty,q,p))
 if ty=='lane':lanes.append(ln)
 if ty=='road_edge':edges.append(ln)
lanes=unary_union(lanes)
for s in polygonize(unary_union(edges)):
 if s.intersection(lanes).length<.01:
  d.polygon(points(np.array(s.exterior.coords)),'#a7bfaa')
for ty,q,p in features:
 if ty=='lane':
  d.line(points(p),'#657885',width=1)
 if ty=='road_line':
  c='#efeee8' if q<=7 else '#ffdc8c'
  if q==6:
   l=sh.LineString(p)
   for j in np.arange(0,l.length,6.3):
    d.line(points(np.array([l.interpolate(j).coords[0],l.interpolate(j+2.6).coords[0]])),c,2)
  else:d.line(points(p),c,2)
 if ty=='road_edge':
  d.line(points(p),'#32444c',6,joint='curve');d.line(points(p),'#f3f2e7',3,joint='curve')
 if ty=='crosswalk':
  p=np.roll(p,-np.argmax(np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1)),axis=0)
  n=round(np.linalg.norm(p[0]-p[1])/.95)
  for j in range(n):
   t=np.array([(j+.15)/n,(j+.68)/n])[:,None]
   d.polygon(points(np.vstack([p[0]+t*(p[1]-p[0]),p[3]+t[::-1]*(p[2]-p[3])])),'#d5d8da')
def frame(t):
 im=Image.new('RGB',(1280,826),paper);g=ImageDraw.Draw(im)
 txt(g,(21,31),'自车提案改变后的车流响应    /    Waymo  7839',28)
 txt(g,(1255,31),'BehaviorBench    PPO 背景交通     %.1f s'%(t*.1),22,dark,'rm')
 center=xy[:,t,k].mean(0)
 origin=np.rint(proj(center)-[span*.5,height*.56]).astype(int)
 delta=distance[t]
 for a,label,offset,co in [(0,'(a)  去掉新增风险项 P',65,rust),(1,'(b)  PAIRF 完整重选',399,sea)]:
  row=tracks[a,t];z=canvas.crop((*origin,*(origin+[span,height])))
  d=ImageDraw.Draw(z);top=offset
  g.rectangle((16,top,1263,top+45),fill=co)
  txt(g,(31,top+23),label,23,'white')
  txt(g,(500,top+23),'提案相同' if t<16 else '1.6 s 时选中提案 '+str([7,10][a]),21,'white')
  txt(g,(1246,top+23),'自车速度    %.1f m/s'%vel[a,t],21,'white','rm')
  viz=lambda pos:np.rint(proj(pos)-origin).astype(int)
  p=viz(xy[a,t]);ids=[i for i,j in enumerate(row) if not j[-1] and j[0]>-9000 and -40<p[i,0]<span+40 and -40<p[i,1]<height+40]
  for i in ids:
   if i not in (k,7):continue
   c=gold if i==k else '#c5f489'
   v=viz(xy[a,max(0,t-18):t+1,i])
   if len(v)>1:d.line(list(map(tuple,v)),c,width=3,joint='curve')
  taken=[]
  for i in ids:
   x0,y0=map(int,p[i]);theta=row[i,4]-angle
   col='gold' if i==k else 'green' if i==7 else 'white'
   symbol=car(col,round(np.rad2deg(theta),1),round(min(row[i,5],row[i,6]*1.98)*scale))
   z.paste(symbol,(x0-symbol.width//2,y0-symbol.height//2),symbol)
   taken.append(sh.box(x0-symbol.width*.45,y0-symbol.height*.43,x0+symbol.width*.45,y0+symbol.height*.43))
  ids.sort(key=lambda i:0 if i==k else 1 if i==7 else 2)
  for i in ids:
   x0,y0=map(int,p[i])
   if not (18<x0<span-18 and 6<y0<height-6):continue
   text=('自车 ' if i==k else '')+str(int(row[i,8]))
   w=46 if i==k else 25
   for dx,dy in ([(0,43),(-60,42),(60,42),(0,-40)] if i==k else [(0,-39),(0,39),(50,-36),(-50,-36),(-50,36),(50,36)]):
    xx,yy=x0+dx,y0+dy
    if not(w<xx<span-w and 14<yy<height-14):continue
    region=sh.box(xx-w,yy-12,xx+w,yy+12)
    if any(r.intersects(region) for r in taken):continue
    color=gold if i==k else '#c7f885' if i==7 else 'white'
    d.line((x0,y0+(13 if dy>0 else -13),xx,yy),fill=color,width=1)
    txt(d,(xx,yy),text,18,color,'mm',dark);taken.append(region);break
  d.line((20,250,20+5*scale,250),fill='white',width=4)
  txt(d,(94,250),'5 m',17,'white','lm',dark)
  im.paste(z,(16,top+46))
 txt(g,(25,753),'两次仿真中自车中心相距  %.2f m'%delta,22)
 txt(g,(1252,753),'同一镜头与比例尺    共同有效时段  0 至 8.2 s',19,dark,'rm')
 g.rectangle((0,778,1280,826),fill=dark)
 txt(g,(24,802),'原始矢量地图    车辆位置来自闭环模拟    两组均到达目标且未接触',20,'white')
 txt(g,(1253,802),'记录  36a5c135ea74afb4',18,'#cadce2','rm')
 return im
if __name__=='__main__':
 for t in (0,16,41,82): frame(t).save('/dev/shm/way%d.png'%t)
 if 'test' in sys.argv:exit()
 path=str(media/'waymo')
 frame(82).save(path+'.png')
 cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x826','-r','10','-i','-','-an','-pix_fmt','yuv420p','-threads','2','-crf','16','-movflags','+faststart',path+'.mp4']
 proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
 for t in range(83):
  b=frame(t).tobytes()
  for j in range({0:6,16:9,82:20}.get(t,1)):proc.stdin.write(b)
 proc.stdin.close();assert proc.wait()==0
 subprocess.run(['ffmpeg','-v','error','-y','-i',path+'.mp4','-filter_complex_threads','2','-vf','scale=960:-2:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4','-loop','0',path+'.gif'],check=True)
