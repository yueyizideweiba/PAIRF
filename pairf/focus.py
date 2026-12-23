"""Compose CARLA camera observations and projected planner reference lines at first divergence."""
from media import *
sys.path.insert(0,'closed')
from layout import axis
from planner import taper
import csv
W=696;H=618;left=0;pad=22;out=Path('media')
def draw_ref(v,j):
 # Vehicle roof coordinates for centroids; dashed lines below are on the road plane.
 l=v['log'][30]; q=l['info']; y,b,ds=q['actions'][q['k']]
 assert b==5.5
 ref=np.load('closed/Town05.npz')['hmid']
 s=l['pos'][0];d=l['err'][0];time=np.arange(0,2.551,.01)
 rel=np.maximum(0,time-.15);travel=l['v'][0]*time-.5*min(.78*b,4.25)*rel**2
 a=axis(ref,s+travel);off=d+(y-d)*taper(travel/ds)
 a[:,0]-=np.sin(a[:,2])*off;a[:,1]+=np.cos(a[:,2])*off
 cam=v['cam'];z=cam['z'];scale=460/math.tan(math.radians(cam['fov'])/2)/z
 xy=np.stack([460+(a[:,1]-cam['y'])*scale,460-(a[:,0]-cam['x'])*scale],axis=1)
 return xy
def frame():
 n,title,ms,t0,st=cases['01'];vs=[read(n,m) for m in ms];summary=[]
 ts=[95,59,95];name=['仅制动','仅按前车风险排序','本文方法']
 headlines=['原车道制动','左移并制动','右移并制动']
 sim=['E 与前车 X 接触','E 与左后车 Y 接触','E 驶过 X，未接触']
 img=Image.new('RGB',(3*W+2*pad,2*H+413),'white');d=ImageDraw.Draw(img)
 for i,v in enumerate(vs):
  x=i*(W+pad);m=x+W*.5
  txt(d,(m,33),'(%s) %s'%('abc'[i],name[i]),45)
  view=(np.array([481,522]),H/404)
  im=photo(v,'01',30,view,W,H,True)
  p=(draw_ref(v,i)-view[0])*view[1]+[W/2,H/2]
  pen=ImageDraw.Draw(im)
  mask=(np.linalg.norm((p[:,None]-((v['pixels'][30]-view[0])*view[1]+[W/2,H/2])[None])/[18,36],axis=-1).min(1)>1.)
  for k in range(24,250,15):
   if not mask[k:k+10].all():continue
   seq=list(map(tuple,p[k:k+10]));pen.line(seq,fill='white',width=11);pen.line(seq,fill='#734406',width=6)
  # Point in the tangent direction at the last visible dash.
  idx2=min(244,max(np.where(p[:,1]>18)[0]))
  u=p[idx2];vec=u-p[idx2-1];vec/=np.linalg.norm(vec);rot=np.array([-vec[1],vec[0]])
  pen.polygon([tuple(q) for q in (u+vec*10,u-vec*11+rot*9,u-vec*11-rot*9)], fill='#754400',outline='white')
  img.paste(im,(x,73));q=v['log'][30]['info'];idx=q['k'];a=q['by_pair'][idx]
  summary.append([ms[i],1.5,*q['actions'][idx][:2],a[0],a[1],a[2],q['score'][idx],q['cost'][idx],q['induced'][idx],(ts[i]/20 if i<2 else ''),['EX','EY',''][i]])
  txt(d,(m,73+H+30),'1.50 s　'+headlines[i],40)
  txt(d,(m-146,73+H+84),'E–X  %.3f'%a[0],42,red);txt(d,(m+146,73+H+84),'E–Y  %.3f'%a[1],42,blue)
  t=ts[i];stage=(np.array([481,413 if t==59 else 279]),H/264)
  pic=photo(v,'01',t,stage,W,H,True)
  img.paste(pic,(x,73+H+138))
  txt(d,(m,73+2*H+184),f'{t/20:.2f} s　'+sim[i],41,red if i<2 else green)
 for j in range(3):
  q=vs[j]['log'][30]['info']; assert q['primary']==0
  assert all(vs[j]['log'][k]['xyz']==vs[0]['log'][k]['xyz'] for k in range(31))
  if j>0:assert vs[j]['log'][30]['info']['allowed']==vs[1]['log'][30]['info']['allowed']
 yy=2*H+321;d.line((0,yy-15,img.width,yy-15),fill='#a0a5a9',width=2)
 for i in range(3):
  u=107+i*28;d.line([u,yy+19,u+17,yy+19],fill='#734406',width=5)
 txt(d,(500,yy+18),'候选路径（制动请求均为 5.5 m/s²）',36)
 txt(d,(1479,yy+18),'E–X、E–Y 为决策时的车对接近分值，取值为 0 至 1',36)
 img=img.crop((0,0,img.width,yy+61))
 img.save(out/'decision.png',dpi=(330,330));img.save(out/'decision.pdf',resolution=330)
 img.thumbnail((1230,1100));img.save('dec.jpg',quality=94)
 with open('audit/weak47_decision.csv','w')as f:
  wr=csv.writer(f);wr.writerow(['method','t','lane_target_m','brake_request','EX','EY','EA','score','cost','induced','impact_s','pair']);wr.writerows(summary)
if __name__=='__main__':frame()
