"""DeepAccident 10 Hz fixed-neighbour replays. All positions are recorded or rebuilt from action logs."""
import os,sys,subprocess
import numpy as np,pandas as pd,shapely as sh
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from functools import lru_cache
from surface import local,corners
from evaluate import read,gaps
from method import vehicle_paths,ACTIONS
OUT=Path('media');OUT.mkdir(exist_ok=True)
base=pd.concat([pd.read_csv(f+'result.csv.gz') for f in ('','confirm/')])
enhanced=pd.concat([pd.read_csv(f+'candidate.csv.gz') for f in ('','confirm/')])
FONTPATH=os.environ.get('SIMSUN','/usr/local/share/fonts/simsun.ttc')
@lru_cache(40)
def font(n):return ImageFont.truetype(FONTPATH,int(n))
CASES=[
 ('Town03_2_10_a',1236,18,None,'交叉口迟接管',[('hold','保持当前运动'),('spread_ego_direct','直接计分：仅制动'),('spread_rear_full','逐车分解：制动并右偏')]),
 ('Town10HD_1_20_a',2022,30,2050,'左转与对向来车', [('record','原记录左转'),('full','网络预测：急刹并右偏'),('spread_rear_full','增加运动校验：右偏')]),
 ('Town03_2_05_a',607,18,None,'路口横穿', [('hold','保持当前运动'),('spread_rear_brake','仅制动'),('spread_rear_full','制动并向左偏转')]),
 ('Town01_1_14_a',8353,30,None,'支路车辆转入', [('record','原记录直行'),('hold','保持当前运动'),('spread_rear_full','制动并向右偏转')])]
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
class Case:
 def __init__(self,spec):
  self.uid,self.ego,self.early,self.rear,self.title,self.meth=spec
  special=self.uid=='Town03_2_10_a'
  delay=1.1 if special else .7
  q=base[(base.uid==self.uid)&(base.ego==self.ego)&(base.early==self.early)&(base.delay==delay)].iloc[0]
  self.town=q.town;self.partner=int(q.partner)
  self.n0,self.n1=int(q.n0),int(q.n1)
  d=read(('../confirm/tracks/' if special else '')+self.uid);e=d[(d.f==self.n0)&(d.id==self.ego)].iloc[0]
  self.e=e
  vel=np.linalg.norm(get_pose(e)[:2]-get_pose(d[(d.f==self.n0-1)&(d.id==self.ego)].iloc[0])[:2])*10
  s=np.array([e.x,e.y,e.yaw,e.L,e.W,vel])
  a=vehicle_paths(s,np.arange(1,self.early*5+1)*.02)[int(special),:,4::5]
  a=np.concatenate([np.broadcast_to(s[:3],(len(a),1,3)),a],1)
  d=d[d.f.between(self.n0,self.n1)]
  self.bodies=d[(d.id!=self.ego)&(np.abs(d.z-e.z)<4)]
  self.rec=d[d.id==self.ego].sort_values('f')[['x','y','yaw']].values
  self.paths=[]
  for name,title in self.meth:
   if name=='record':p=self.rec.copy()
   else:
    tb=enhanced if name.startswith('spread') else base
    row=tb[(tb.uid==self.uid)&(tb.ego==self.ego)&(tb.early==self.early)&(tb.delay==delay)&(tb.method==name)].iloc[0]
    p=a[int(row['index'])]
   neigh=self.bodies
   g=gaps(*p[neigh.f-self.n0].T,e.L,e.W,*[neigh[col].values for col in ('x','y','yaw','L','W')])
   if name!='record':assert abs(row.min_gap-np.min(g))<1e-5,(self.uid,row.min_gap,np.min(g))
   when=neigh.f[g<=0].min()
   t=int(when)-self.n0 if np.isfinite(when) else self.early
   hitid=int(neigh.id[(neigh.f==when)&(g<=0)].iloc[0]) if np.isfinite(when) else None
   self.paths.append((p,t,hitid,np.min(g)))
   print(self.uid,name,round(g.min(),3),t,hitid,flush=True)
  self.area=local(q.town,e.x,e.y,e.z)
  self.lines=[]
  with np.load('geo/'+q.town+'_lines.npz') as z:
   for k in z.files:
    v=z[k]
    same=(np.abs(v[:,3]-e.z)<4.)&(np.hypot(v[:,1]-e.x,v[:,2]-e.y)<70)
    if not same.any():continue
    typ,c=k.split('_')[-2:]
    if typ.startswith('Broken'):same&=(v[:,0]%6.)<3.
    for seg in np.split(v,np.flatnonzero(np.diff(same))+1):
     if len(seg)>1 and same[np.searchsorted(v[:,0],seg[0,0])]:self.lines.append((seg[:,1:3],c,float(seg[0,4])))
  ids=[self.partner]+([self.rear] if self.rear else [])
  self.focus=self.bodies[self.bodies.id.isin(ids)]
 def view(self,t):
  pts=[p[:min(j,t)+1,:2] for p,j,_,_ in self.paths]
  pts.append(self.focus[self.focus.f.between(self.n0+min(t,kmin:=min(r[1] for r in self.paths)),self.n0+t)][['x','y']].values)
  pts=np.concatenate(pts)
  lo,hi=pts.min(0),pts.max(0)
  center=(lo+hi)/2
  rad=max(21.,hi[0]-lo[0]+11.,(hi[1]-lo[1]+10.)/.98)
  return center,rad
 def draw(self,t,weight=1,fixed=False):
  W=500*weight;H=490*weight;G=11*weight;T=60*weight;B=57*weight
  center,rad=self.view(t)
  if fixed:
   xyz=np.concatenate((self.focus[['x','y']].values,self.rec[:,:2]))
   center=(xyz.min(0)+xyz.max(0))*.5
   rad=max(np.ptp(xyz[:,0])+10,(np.ptp(xyz[:,1])+10)/.98)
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
    if kind=='truck' or L/M>=2.79:name+='_t'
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
    if n==0 and self.town=='Town03' and not fixed:first=1
    if self.ego==1236:first=1 if n==0 else -1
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
   if self.ego==1236 and i==self.early:
    # Enlarge the two actual contact corners, using the same location and size in every panel.
    a,b=boxes[self.ego],boxes[self.partner]
    x0,y0=pt([-77.35,-138.9])
    k=weight
    bx,by,bw,bh=[z*k for z in (220,322,265,153)]
    anchor=np.array([-77.35,-138.9])
    loc=lambda v:tuple((np.array(v)-anchor)*(81*k)+[(bx+bw/2),(by+bh/2)])
    region=sh.box(-77.35-2.1,-138.9-1.5,-77.35+2.1,-138.9+1.5)
    inset=Image.new('RGB',(bw,bh),'#e9efee')
    draw=ImageDraw.Draw(inset)
    for shape,fill,stroke in [(a,'#f8d481','#935510'),(b,'#a3cde3','#185277')]:
     for pp in parts(shape.intersection(region)):
      corners0=[tuple(np.array(loc(z))-[bx,by]) for z in pp.exterior.coords]
      draw.polygon(corners0,fill=fill,outline=stroke,width=2*k)
    for pp in parts(a.intersection(b)):
     if len(pp.exterior.coords)<3:continue
     draw.polygon([tuple(np.array(loc(z))-[bx,by]) for z in pp.exterior.coords],fill=RED)
    xy0=pt(anchor)
    xi0,yi0=xy0
    d.line([(xi0+15*k,yi0+15*k),(bx,by)],fill='#15405e',width=k*2)
    panel.paste(inset,(bx,by));d.rectangle((bx,by,bx+bw,by+bh),outline='#15405e',width=2*k)
    d.rectangle((bx,by,bx+bw,by+32*k),fill='#15405e')
    centred(d,(bx+bw/2,by+16*k),'车体局部 %+.2f m'%mingap,22*k,'white')
   allout.paste(panel,(cx,T))
   title='（'+'abc'[j]+'）'+self.meth[j][1]
   centred(head,(cx+W/2,28*weight),title,26*weight,NAVY,0)
   if hit:foot='与 '+str(hit)+' 接触';color=RED
   elif t>=self.early:foot='最小投影间隙 %.2f m'%mingap;color='#126253'
   else:
    gap=min([float(gaps(*path[i],self.e.L,self.e.W,r.x,r.y,r.yaw,r.L,r.W)) for r in record.itertuples()])
    foot='当前投影间隙 %.2f m'%gap;color=NAVY
   centred(head,(cx+W/2,H+T+26*weight),foot,25*weight,color)
  return allout
def save(spec,video=False):
 c=Case(spec)
 key=c.draw(c.early,2)
 key.save(OUT/(c.uid+'.png'),dpi=(450,450))
 if not video:return
 mp4=OUT/(c.uid+'.mp4')
 gif=OUT/(c.uid+'.gif')
 frames=[c.draw(t,2,True).resize((1522,606),Image.Resampling.LANCZOS) for t in range(c.early+1)]
 ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1522x606','-r','5','-i','-','-an','-threads','2','-vcodec','libx264','-preset','fast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(mp4)],stdin=subprocess.PIPE)
 for img in [frames[0]]*3+frames+[frames[-1]]*9:ff.stdin.write(img.tobytes())
 ff.stdin.close();assert ff.wait()==0
 anim=[im.resize((1064,424),Image.Resampling.LANCZOS) for im in frames]
 anim[0].save(gif,save_all=True,append_images=anim[1:],duration=[800]+[200]*(len(frames)-2)+[2000],loop=0,optimize=True)
if __name__=='__main__':
 for spec in CASES:
  if '--confirm' not in sys.argv or spec[1]==1236:save(spec,'--video' in sys.argv)
