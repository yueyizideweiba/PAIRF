"""Inspect the onset from the unmodified recorded path versus fixed braking and the protected model."""
import pandas as pd, numpy as np, math,subprocess,os,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
from surface import local,corners
import shapely as sh
import method
from detection import gap
method.DELAYS=np.zeros(1)
FONTPATH=os.environ.get('SIMSUN','/usr/local/share/fonts/simsun.ttc')
@lru_cache(40)
def font(n):return ImageFont.truetype(FONTPATH,int(n))
COL=['#b2700b','#176798','#8e5043'];RED='#aa342f';NAVY='#162f44'
def get_pose(r):return np.array([r.x,r.y,r.yaw])
def truck(hue):
 c={'gold':'#ffc44e','blue':'#6eacd4','white':'#e4e9eb'}[hue]
 im=Image.new('RGBA',(640,232))
 d=ImageDraw.Draw(im)
 d.rounded_rectangle((10,8,632,224),14,fill='#202a36')
 d.rounded_rectangle((3,2,453,231),10,fill='#5d6c77',outline='#303b45',width=7)
 d.rectangle((10,11,445,221),fill=c)
 for x in range(24,442,18):d.line((x,16,x,218),fill='#36435140',width=3)
 d.rounded_rectangle((464,4,639,228),20,fill=c,outline='#343b46',width=6)
 d.rounded_rectangle((481,17,612,215),13,fill='#2e3f48')
 d.rounded_rectangle((474,31,574,201),12,fill=c)
 for y in (21,161):d.rounded_rectangle((619,y,630,y+54),5,fill='#fff5c9')
 return im
ART={n:Image.open('assets/'+n+'.png').convert('RGBA').transpose(Image.Transpose.FLIP_LEFT_RIGHT) for n in ('gold','blue','white')}
ART.update({n+'_t':truck(n) for n in ('gold','blue','white')})
@lru_cache(128)
def art(name,L,W):
 im=ART[name];f=min(L/im.width,W/im.height)
 return im.resize((max(1,int(f*im.width)),max(1,int(f*im.height))),Image.Resampling.LANCZOS)
def centred(d,xy,text,fs,color,stroke=0,outline='white'):
 d.text(tuple(xy),text,fill=color,font=font(fs),anchor='mm',stroke_width=stroke,stroke_fill=outline)
def parts(g):
 if g.geom_type=='Polygon':yield g
 elif hasattr(g,'geoms'):
  for p in g.geoms:yield from parts(p)
class Scene:
 def __init__(self,uid,eid,threat,rear=None):
  self.uid=uid;self.eid=eid;self.op=threat;self.rear=rear
  q=pd.read_csv('direction.csv')
  r=q[(q.uid==uid)&(q.eid==eid)&(q.wait==7)].set_index('strategy')
  e=r.loc['protected']; assert e.active==1
  self.start=max(1,int(e.alarm)-10);self.warn=int(e.alarm);self.run=int(e.execute);self.end=int(e.until)
  self.obs=pd.read_csv(('confirm/' if e.split=='test' else '')+'tracks/'+uid+'.csv.gz');d=self.obs
  self.pose=d[(d.id==eid)&(d.f==self.run)].iloc[0]
  s=self.pose;state=np.array([s.x,s.y,s.yaw,s.L,s.W,e.speed])
  eg=d[(d.id==eid)&d.f.between(self.start,self.end)].sort_values('f')
  hist=eg[['x','y','yaw']].to_numpy();point=self.run-self.start
  paths=method.vehicle_paths(state,np.arange(1,151)*.02)[0,:,4::5,:]
  self.path=[];self.events=[];self.last=[];self.gap=[];self.times=[]
  for k in ['record','aeb','protected']:
   ix=int(r.loc[k,'index'])
   path=hist.copy()
   if ix>0:path[point+1:]=paths[ix,:self.end-self.run]
   self.path.append(path)
   req=r.loc[k]
   hit=int(req['at']) if req.hit else self.end
   self.last.append(hit); self.events.append(int(req['object']) if req.hit else -1)
   self.gap.append(req.min_gap)
   self.times.append(k)
  self.head=f'重选后制动 {e.b:g} m/s²' if e.b>0 else '避让'
  if e.lat!=0:self.head=f'制动 {e.b:g} m/s² 并'+('左偏' if e.lat<0 else '右偏')
  self.area=local(uid.split('_')[0],s.x,s.y,s.z)
  self.lines=[]
  with np.load('geo/'+uid.split('_')[0]+'_lines.npz') as z:
   for k in z.files:
    v=z[k]
    same=(np.abs(v[:,3]-s.z)<4.)&(np.hypot(v[:,1]-s.x,v[:,2]-s.y)<70)
    if not same.any():continue
    typ,c=k.split('_')[-2:]
    if typ.startswith('Broken'):same&=(v[:,0]%6.)<3.
    for seg in np.split(v,np.flatnonzero(np.diff(same))+1):
     if len(seg)>1 and same[np.searchsorted(v[:,0],seg[0,0])]:self.lines.append((seg[:,1:3],c,float(seg[0,4])))
  self.ids=[eid,threat]+([rear] if rear else [])
  self.near=d[(d.id!=eid)&(d.f.between(self.start,self.end))&((d.z-s.z).abs()<2.5)]
  xy=self.near[self.near.id.isin(self.ids)][['x','y']].to_numpy()
  allpts=np.concatenate([*map(lambda p:p[:,:2],self.path),xy])
  self.extent=np.ptp(allpts,axis=0);self.center=(allpts.max(0)+allpts.min(0))*.5
  print(uid,self.start,self.warn,self.run,self.end,self.extent,self.last,self.gap)

  self.ego=eid;self.e=self.pose;self.partner=threat;self.town=uid.split('_')[0]
  self.n0=self.start;self.n1=self.end;self.early=self.end-self.start
  self.paths=[(a,k-self.n0,None if h<0 else h,g) for a,k,h,g in zip(self.path,self.last,self.events,self.gap)]
  self.bodies=self.near;self.meth=[('record','数据集原始轨迹'),('aeb','触发后急刹 6 m/s²'),('protected',self.head)]
 def view(self,t):
  return self.center,max(self.extent[0]+11,self.extent[1]+11)
 def draw(self,t,weight=1,fixed=False):
  W=500*weight;H=490*weight;G=11*weight;T=60*weight;B=57*weight
  center,rad=self.view(t)
  s=W/rad
  def pt(xy):return (np.array(xy)-center)*s+[W/2,H/2]
  def pts(xy):return list(map(tuple,pt(xy)))
  def lw(m):return max(weight,int(s*m))
  allout=Image.new('RGB',(3*W+2*G,H+T+B),'white');head=ImageDraw.Draw(allout)
  card=Image.new('RGB',(W,H),'#d5dfd3')
  d=ImageDraw.Draw(card)
  road='#697781';edge='#fffdeb'
  for p in parts(self.area):
   d.polygon(pts(p.exterior.coords),fill=road,outline=edge,width=lw(.22))
   for hole in p.interiors:
    if sh.Polygon(hole).area>.55:d.polygon(pts(hole.coords),fill='#becfc2',outline=edge,width=lw(.18))
  for coords,c,w in self.lines:
   d.line(pts(coords),fill=('#e5c776' if c=='Yellow' else '#cdd5d4'),width=lw(min(.20,max(.085,w))))
  for j,(path,end,hitid,mingap) in enumerate(self.paths):
   i=min(end,t);hit=hitid if t>=end else None;cx=j*(W+G)
   panel=card.copy();d=ImageDraw.Draw(panel)
   # Only draw executed trajectories and the current log frame.
   record=self.bodies[self.bodies.f==self.n0+i]
   focus=[self.ego,self.partner]+([self.rear] if self.rear else [])
   for ind,ident in enumerate(focus):
    if ident==self.ego:track=path[:i+1,:2]
    else:track=self.bodies[(self.bodies.id==ident)&(self.bodies.f<=self.n0+i)].sort_values('f')[['x','y']].values
    if len(track)>1:
     d.line(pts(track),fill='#f7eac5' if ind==0 else '#d3ecf9',width=lw(.32))
     d.line(pts(track),fill=['#fbba3c','#1e7ba7','#7d4c37'][ind],width=lw(.16))
    if len(track):
     for pt0 in track[::5]:
      x,y=pt(pt0);r=lw(.11)
      d.ellipse((x-r,y-r,x+r,y+r),fill='white',outline=COL[ind],width=weight)
   labels=[];boxes={};alive=[]
   def draw_actor(ident,pose,L,M,kind):
    x,y=pt(pose[:2]);ang=pose[2]
    if x < -s*L or x > W+s*L or y <-s*L or y>H+s*L:return
    body=corners(pose[:2],ang,L,M)
    principal=ident in focus
    if principal:boxes[ident]=sh.Polygon(body)
    if kind in ('pedestrian','cyclist'):
     a=max(lw(.2),round(s*M*.5))
     d.ellipse((x-a,y-a,x+a,y+a),fill='#af789c',outline='white',width=weight);return
    name='gold' if ident==self.ego else ('blue' if ident==self.partner else 'white')
    if kind=='truck':name+='_t'
    icon=art(name,int(L*s),int(M*s)).rotate(-np.rad2deg(ang),resample=Image.Resampling.BICUBIC,expand=True)
    if principal:
     frame=pts(np.vstack([body,body[:1]]))
     d.line(frame,fill=['#ffe2a5','#acd9f3','#ffe6ce'][focus.index(ident)],width=max(weight,lw(.095)))
    px=int(round(x-icon.width/2));py=int(round(y-icon.height/2))
    panel.paste(icon,(px,py),icon)
    alive.append(sh.Polygon(pt(body)).buffer(2*weight))
    if principal:labels.append((focus.index(ident),ident,x,y,pose,L,M))
   for r in record.itertuples():
    draw_actor(r.id,get_pose(r),r.L,r.W,r.cls)
   draw_actor(self.ego,path[i],self.e.L,self.e.W,self.e.cls)
   if hit:
    shape=boxes[self.ego].intersection(boxes[hit]);assert not shape.is_empty
    loc=pt(shape.centroid.coords[0]);r=13*weight
    x,y=loc
    for col,wd in [('white',5),(RED,3)]:
     d.ellipse((x-r,y-r,x+r,y+r),outline=col,width=wd*weight)
    for h in [-1,1]:d.line((x-r*.48,y+h*r*.48,x+r*.48,y-h*r*.48),fill=RED,width=3*weight)
   stamp='%.1f s'%(i/10)
   d.rectangle((0,0,93*weight,35*weight),fill='#293f53')
   centred(d,(46*weight,17*weight),stamp,23*weight,'white')
   alive.append(sh.box(0,0,95*weight,37*weight))
   for n,ident,x,y,p,L,M in sorted(labels):
    text=('自车 ' if n==0 else '')+str(ident)
    fs=23*weight
    wi=int(font(fs).getlength(text))+12*weight;hi=31*weight
    options=[]
    first=(1 if (n==0 and self.town=='Town01') or (n==1 and self.rear) else -1)


    for dd in [0.,-.7,.7,-1.4,1.4,-2.1,2.1]:
     for sign in [first,-first]:
      mid=np.array([x+sign*(wi/2+s*(M*.5+1.18)),y+dd*hi])
      mid=np.clip(mid,[wi/2+3*weight,hi/2+3*weight],[W-wi/2-3*weight,H-hi/2-3*weight])
      u,v=mid
      box=sh.box(u-wi*.5,v-hi*.5,u+wi*.5,v+hi*.5)
      optioncost=sum(a.intersection(box).area for a in alive)/weight**2+abs(dd)+5*(sign!=first)
      options.append((optioncost,mid,box))
    _,(u,v),b=min(options,key=lambda z:z[0])
    alive.append(b.buffer(weight*3))
    if b.distance(sh.Point(x,y))>s*M*.8:
     offset=np.array([u-x,v-y]);offset=offset/np.linalg.norm(offset)
     origin=np.array([x,y])+offset*s*M*.55
     d.line([tuple(origin),(u,v)],fill='white',width=2*weight)
    d.rounded_rectangle(b.bounds,3*weight,fill=COL[n])
    centred(d,(u,v),text,fs,'white')
   allout.paste(panel,(cx,T))
   title='（'+'abc'[j]+'）'+self.meth[j][1]
   centred(head,(cx+W/2,28*weight),title,26*weight,NAVY,0)
   if hit:foot='与 '+str(hit)+' 接触';color=RED
   elif t>=self.early:foot='最小投影间隙 %.2f m'%mingap;color='#126253'
   else:
    near_gap=min([float(gap(*path[i],self.e.L,self.e.W,r.x,r.y,r.yaw,r.L,r.W)) for r in record.itertuples()])
    foot='当前投影间隙 %.2f m'%near_gap;color=NAVY
   if not hit and t<self.early:
    stage=['预警前','确认风险','制动中'][int(self.start+i>=self.warn)+int(self.start+i>=self.run)]
    if j==0:stage='原轨迹'
    if self.start+i>=self.run and j>0 and i>1 and np.linalg.norm(path[i,:2]-path[i-1,:2])<.01:stage='已停车'
    foot=stage+'  ·  投影间隙 %.2f m'%near_gap
   centred(head,(cx+W/2,H+T+26*weight),foot,24*weight,color)
  return allout

OUT=Path('media');OUT.mkdir(exist_ok=True)
def run(spec):
 c=Scene(*spec)
 key=c.draw(c.early,2)
 key.save(OUT/(c.uid+'.png'),dpi=(450,450))
 if "--video" not in sys.argv:return
 mp4=OUT/(c.uid+'.mp4')
 gif=OUT/(c.uid+'.gif')
 frames=[c.draw(t,2,False).resize((1522,606),Image.Resampling.LANCZOS) for t in range(c.early+1)]
 ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1522x606','-r','5','-i','-','-an','-threads','2','-vcodec','libx264','-preset','fast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(mp4)],stdin=subprocess.PIPE)
 for img in [frames[0]]*3+frames+[frames[-1]]*9:ff.stdin.write(img.tobytes())
 ff.stdin.close();assert ff.wait()==0
 anim=[im.resize((1064,424),Image.Resampling.LANCZOS) for im in frames]
 anim[0].save(gif,save_all=True,append_images=anim[1:],duration=[800]+[200]*(len(frames)-2)+[2000],loop=0,optimize=True)

if __name__=='__main__':
 for spec in [('Town07_1_06_n',4049,4044,4054),('Town04_2_34_a',5047,5046,None)]:run(spec)
