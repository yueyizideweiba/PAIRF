"""Real world clips, 25 Hz samples, 12.5 fps playback. Uses the frozen outputs of rolling13.py.
Run: from risk_avoidability with revision/triad on PYTHONPATH, see README.md
No interpolation of track position, heading, velocity or elapsed time. No feedback to any vehicle.
"""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageColor
from functools import lru_cache
import numpy as np,pandas as pd,sys,os,subprocess,hashlib,cv2,math,json
import maneuver as m
import shapely as sh
cv2.setNumThreads(1)
R=Path.cwd();s=R/'revision/动作配对版/study/dynamic';out=Path(os.environ.get('Z',Path(__file__).resolve().parent))
assets=R/'revision/paper/assets'
data={
 'round':('rounD',21,[556,555,557],21145,21328,57.6,'环岛入口的车流交织','556 号车驶入环岛，先跟随货车，随后沿环道转弯。','观察前方货车 555 与后车 557 各自的风险变化。'),
 'junction':('inD',15,[97,95,96],6728,6865,43.2,'路口减速与交叉通行','97 号车接近路口时减速，95 号车转弯，96 号车直行。','跟踪两辆来车，判断哪辆车更接近自车的预计路径。'),
 'merge':('exiD',20,[450,442,445],7550,7749,57.6,'匝道与主路的车辆并行','450 号车沿匝道行驶，与 442 号车逐渐靠近、并行，再拉开距离。','观察入流角度改变后，车辆近距离并行时的风险变化。')}
W,H=960,720
ink='#163347';slate='#445b6a';pale='#edf2f4';line='#c4d0d5';dark='#0d2638';sea='#006e61';blue='#105da9';sun='#ffc545';yellow='#ffdb66'
accent=[yellow,'#9affb3','#78e0ff']
@lru_cache(50)
def font(n):return ImageFont.truetype('/usr/local/share/fonts/simsun.ttc',n)
def text(d,p,t,n=20,c=ink,anchor='lm',outline=None):
 d.text(p,t,fill=c,font=font(n),anchor=anchor,stroke_width=2 if outline else 0,stroke_fill=outline)
@lru_cache(None)
def symbol(key):
 im=Image.open(assets/(key+'.png')).convert('RGBA')
 pixels=np.array(im)
 contours,_=cv2.findContours((pixels[:,:,:3].min(2)<220).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
 mask=np.zeros(pixels.shape[:2],np.uint8)
 cv2.drawContours(mask,[max(contours,key=cv2.contourArea)],0,255,-1)
 im.putalpha(Image.fromarray(mask));im=im.crop(im.getbbox()).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
 return im
@lru_cache(256)
def scaled(key,w,h):
 im=symbol(key)
 scale=min(w/im.width,h/im.height)
 nw,nh=round(im.width*scale),round(im.height*scale)
 # Preserve vehicle silhouette. On long trucks only extend the middle cargo section.
 if key=='truck' and nw<w-1:
  left,right=im.width//4,im.width*2//5
  a=round(left*scale);b=round((im.width-right)*scale)
  dst=Image.new('RGBA',(w,nh));dims=[(0,left,a,0),(left,right,w-a-b,a),(right,im.width,b,w-b)]
  for u,v,width,x in dims:dst.paste(im.crop((u,0,v,im.height)).resize((width,nh),Image.Resampling.LANCZOS),(x,0))
  return dst
 return im.resize((nw,nh),Image.Resampling.LANCZOS)
# Single colour scale shared by all clips, same at all frames. No per-frame normalization.
stops=[(0,'#104285'),(.06,'#1a95d5'),(.18,'#00cabe'),(.35,'#e6d835'),(.60,'#ff9938'),(1.,'#de4330')]
lut=np.array([np.interp(np.arange(256)/255,[s[0] for s in stops],[ImageColor.getrgb(s[1])[k] for s in stops]) for k in range(3)]).T.round().astype('uint8')
alut=np.rint(255*np.interp(np.arange(256)/255,[0,.05,.16,.4,1.],[0,.46,.62,.73,.78])).astype('uint8')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def convert(name):
 ds,r,ids,first,last,span,head,note,note2=data[name]
 path=R/'highD_inD_exiD_rounD'/(ds+'-dataset')/'data'
 files=[path/f'{r}_tracks.csv',path/f'{r}_tracksMeta.csv',path/f'{r}_recordingMeta.csv',path/f'{r}_background.png',s/f'{name}.npz']
 a=dict(np.load(files[4]))
 meta=pd.read_csv(files[2]).iloc[0]
 raw=pd.read_csv(files[0],usecols=range(11))
 cl=pd.read_csv(files[1]).set_index('trackId')['class']
 z=raw[raw.frame.between(first,last)].copy().sort_values(['trackId','frame'])
 z['yaw']=np.pi/2-np.deg2rad(z.heading)
 idx=['trackId','frame']
 fields=['xCenter','yCenter','yaw','width','length','xVelocity','yVelocity']
 archived=pd.read_csv(s/f'{ds}_{r}_tracks.csv.gz').sort_values(idx)
 assert len(z)==len(archived)
 np.testing.assert_allclose(z[idx+fields],archived[idx+fields],rtol=0,atol=1e-10)
 assert (cl.loc[z.trackId].values==archived['class'].values).all()
 N=last-first+1;sc=meta.orthoPxToMeter*{'rounD':10,'exiD':6,'inD':12}[ds]
 assert np.isclose(a['scale'],sc) and meta.frameRate==25
 t=a['t'];assert a['maps'].shape==(N,145,193)
 for rank,i in enumerate(ids):
  q=z[z.trackId==i]
  assert np.array_equal(q.frame,np.arange(first,last+1))
  np.testing.assert_allclose(q[fields].values,t[rank],rtol=0,atol=1e-10)
 area=m.surface(ds,r)
 assert sh.contains_xy(area,*t[:,:,:2].transpose(2,0,1)).all()
 z=z[['frame','trackId']+fields]
 groups=[q.values for _,q in z.groupby('frame')]
 bg=np.array(Image.open(files[3]).convert('RGB'))
 # Convert each world point to the corresponding orthophoto cell (top-left origin).
 assert np.all(bg[(-t[:,:,1]/sc).astype(int),(t[:,:,0]/sc).astype(int)].max(-1)>0)
 step=span/192; zoom=W/span
 # Rasterize the road polygon at display resolution with a common world-space origin.
 xr,yr=a['center'].T
 x0=xr.min()-span/2;y0=yr.max()+span*3/8
 road=np.zeros((math.ceil((y0-yr.min())*zoom+H/2)+3,math.ceil((xr.max()-x0)*zoom+W/2)+3),np.uint8)
 def polycoord(ring):return np.rint((np.asarray(ring.coords)-[x0,y0])*[zoom,-zoom]).astype(np.int32)
 for poly in sh.get_parts(area):
  if not isinstance(poly,sh.Polygon):continue
  cv2.fillPoly(road,[polycoord(poly.exterior),*[polycoord(x) for x in poly.interiors]],255)
 chart=a['score']
 csv=pd.read_csv(s/f'{name}.csv')
 np.testing.assert_allclose(csv.iloc[:,4:6],chart,atol=1.e-7)
 # External-facing metadata identifies sources and locations, not redistributable raw trajectories.
 vel=a['v'];turn=np.abs(np.diff(np.unwrap(t[:,:,2],axis=1))).max(axis=1)*180/np.pi
 report=dict(dataset=ds,recording=r,frames=[first,last],unique_agents=int(z.trackId.nunique()),all_raw_rows_verified=len(z),highlighted=ids,
  frameRate=25,playback_rate=.5,scale_m_per_pixel=sc,grid_step_m=step,max_per_frame_heading_change_deg=turn.tolist(),sha256={f.name:sha(f) for f in files},
  exposure_min=chart.min(0).tolist(),exposure_max=chart.max(0).tolist(),exposure_peak_frame=(first+chart.argmax(0)).tolist())
 print(name,report,flush=True)
 if '--check' in sys.argv:
  metadata=json.loads(Path(__file__).with_name(name+'.json').read_text())
  assert report==metadata
  return
 if '--preview' not in sys.argv:(out/(name+'.json')).write_text(json.dumps(report,indent=2))
 def frame(k):
  current=a['center'][k];cx,cy=current
  def xy(x,y):return round(W/2+(x-cx)*zoom),round(H/2-(y-cy)*zoom)
  sx=zoom*sc
  # The pixel centre at image index 0 has world x=0.5*sc, y=-0.5*sc.
  warp=np.array([[sx,0,W/2-cx*zoom+sx*.5],[0,sx,H/2+cy*zoom+sx*.5]])
  src=cv2.warpAffine(bg,warp,(W,H),flags=cv2.INTER_LINEAR)
  active=(src.max(2)>1)
  src[~active]=[16,40,57]
  i=round((cx-x0)*zoom-W/2);j=round((y0-cy)*zoom-H/2)
  # Array rows increase with world y. Display pixels increase downwards.
  f=cv2.resize(a['maps'][k,::-1],(965,725),interpolation=cv2.INTER_LINEAR)[2:722,2:962]
  img=Image.fromarray(src)
  mask=active&(road[j:j+H,i:i+W]>0)
  ix=np.clip(np.rint(f*255),0,255).astype('uint8')
  img.paste(Image.fromarray(lut[ix]),(0,0),Image.fromarray(alut[ix]*mask))
  d=ImageDraw.Draw(img)
  labels=[]
  for rank,i in enumerate(ids):
   hist=[xy(*q[:2]) for q in t[rank,max(0,k-35):k+1]]
   if len(hist)>1:
    d.line(hist,fill=dark,width=7,joint='curve');d.line(hist,fill=accent[rank],width=4,joint='curve')
  for _,i,x,y,yaw,w,l,vx,vy in groups[k]:
   i=int(i);u,v=xy(x,y)
   if not (-l*zoom<=u<=W+l*zoom and -l*zoom<=v<=H+l*zoom):continue
   if cl[i] in ['pedestrian','bicycle'] or l<1.3:
    b=6 if cl[i]=='pedestrian' else 9
    d.ellipse((u-b,v-b,u+b,v+b),fill='#ebe8dc',outline=dark,width=2);continue
   rank=ids.index(i) if i in ids else -1
   key='truck' if cl[i] in ['truck','bus'] else ['gold','green','blue','white'][rank]
   theta=np.pi/2-yaw
   sprite=scaled(key,round(l*zoom),round(w*zoom)).rotate(np.degrees(theta),expand=True,resample=Image.Resampling.BICUBIC)
   img.paste(sprite,(u-sprite.width//2,v-sprite.height//2),sprite)
   if rank<0:continue
   forward=np.array([np.cos(theta),np.sin(theta)])*l*.5;lateral=np.array([-np.sin(theta),np.cos(theta)])*w*.5
   points=[xy(*(np.array([x,y])+a1*forward+a2*lateral)) for a1,a2 in [(1,1),(1,-1),(-1,-1),(-1,1),(1,1)]]
   d.line(points,fill=dark,width=5,joint='curve');d.line(points,fill=accent[rank],width=3,joint='curve')
   if not (0<=u<=W and 0<=v<=H):continue
   # Offsets are constant per actor within a clip to avoid frame-to-frame label jumps.
   dx,dy={'merge':[(-60,60),(45,-45),(0,60)],'junction':[(105,-105),(105,105),(-90,60)],'round':[(0,75),(-60,75),(45,-60)]}[name][rank]
   labels.append((rank,i,u,v,dx,dy))
  for rank,i,u,v,dx,dy in labels:
   b=54 if rank==0 else 31
   x=int(np.clip(u+dx,b+7,W-b-7));y=int(np.clip(v+dy,23,H-24))
   c=accent[rank]
   d.line([(u,v),(x,y)],fill=dark,width=4);d.line([(u,v),(x,y)],fill=c,width=2)
   d.rounded_rectangle((x-b,y-16,x+b,y+16),radius=4,fill=dark,outline=c,width=2)
   text(d,(x,y),('自车 ' if rank==0 else '')+str(i),22,c,'mm')
  d.line([(22,690),(22+round(5*zoom),690)],fill=dark,width=8)
  d.line([(22,690),(22+round(5*zoom),690)],fill='white',width=4)
  text(d,(30+round(5*zoom),690),'5 m',21,'white','lm',dark)
  canvas=Image.new('RGB',(1360,844),'#f7f8f8');canvas.paste(img,(0,62));g=ImageDraw.Draw(canvas)
  g.rectangle((0,0,1360,61),fill=dark)
  text(g,(24,31),head,31,'white')
  text(g,(936,31),f'{ds}  /  录像 {r}   第 {first+k} 帧',23,'#d5edf0','rm')
  text(g,(985,31),'实测轨迹回放',22,'#d4ebed')
  text(g,(1334,31),f'{k/25:.2f} s',27,'white','rm')
  l=986;rgt=1334
  text(g,(l,106),'自车 '+str(ids[0]),26)
  text(g,(rgt,106),f'{vel[k,0]:.1f} m/s',26,slate,'rm')
  g.line((l,139,rgt,139),fill=line,width=2)
  text(g,(l,174),'按当前速度和方向直行 3 s',23)
  text(g,(l,210),'自车当前位置的风险场暴露值',21,slate)
  for rank,(clr,bc) in enumerate([(sea,'#d8f1e7'),(blue,'#d6e8f9')]):
   i=ids[rank+1];y=265+rank*57
   g.rounded_rectangle((l,y-18,l+95,y+18),radius=4,fill=bc)
   text(g,(l+48,y),str(i)+' 号',22,clr,'mm')
   text(g,(l+197,y),f'{chart[k,rank]:.3f}',26,clr,'rm')
   text(g,(rgt,y),f'{vel[k,rank+1]:.1f} m/s',20,slate,'rm')
  x1=l+46;x2=rgt-5;bottom=516;upper=374
  for j0 in range(3):
   y=bottom-j0*(bottom-upper)/2
   g.line((x1,y,x2,y),fill=line,width=1)
   text(g,(x1-10,y),f'{.2*j0:.1f}',18,slate,'rm')
  for rank,clr in enumerate([sea,blue]):
   a1=[(x1+j0*(x2-x1)/(N-1),bottom-q/.4*(bottom-upper)) for j0,q in enumerate(chart[:k+1,rank])]
   if len(a1)>1:g.line(a1,fill=clr,width=4,joint='curve')
   x,y=a1[-1];g.ellipse((x-5,y-5,x+5,y+5),fill=clr)
  for j0 in range(0,math.ceil(N/25),2):
   x=x1+(x2-x1)*25*j0/(N-1)
   text(g,(x,bottom+22),str(j0),18,slate,'mm')
  text(g,(rgt,bottom+22),'s',17,slate,'rm')
  g.line((l,571,rgt,571),fill=line,width=2)
  text(g,(l,602),'路面颜色表示各起点的暴露值',22)
  text(g,(l,637),'对两辆邻车取较大值，暖色较高',20,slate)
  canvas.paste(Image.fromarray(lut[None,:,:]).resize((348,17)),(l,663))
  for j0 in range(5):
   text(g,(l+348*j0/4,706),['0','0.25','0.50','0.75','1'][j0],18,slate,'mm')
  text(g,(l,751),'彩色实线为最近 1.4 s 实测轨迹',19,slate)
  g.rectangle((0,782,1360,844),fill=dark)
  text(g,(23,813),note,23,'white')
  text(g,(1337,813),'25 Hz 逐帧更新   /   0.5 倍速',21,'#cde3ed','rm')
  return canvas
 if '--preview' in sys.argv:
  gallery=Image.new('RGB',(1360,844))
  for i,k in enumerate([0,N//3,N*2//3,N-1]):
   f=frame(k);gallery.paste(f.resize((680,422)),(680*(i%2),422*(i//2)))
   if i==1:f.save('/tmp/plate25/'+name+'pic.png')
  gallery.save('/tmp/plate25/'+name+'test.jpg',quality=94)
  return
 proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1360x844','-r','25/2','-i','-','-an','-pix_fmt','yuv420p','-threads','1','-crf','16','-movflags','+faststart',str(out/(name+'.mp4'))],stdin=subprocess.PIPE)
 keyframe={'round':67,'junction':60,'merge':64}[name]
 for k in range(N):
  f=frame(k)
  if k==keyframe:f.save(out/(name+'.png'))
  proc.stdin.write(f.tobytes())
 proc.stdin.close();assert proc.wait()==0
 subprocess.run(['ffmpeg','-loglevel','error','-y','-threads','1','-i',str(out/(name+'.mp4')),'-filter_complex_threads','1','-filter_threads','1','-vf','scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4','-loop','0',str(out/(name+'.gif'))],check=True)
 gif=Image.open(out/(name+'.gif'))
 assert gif.n_frames==N and gif.info['duration']==80
if __name__=='__main__':
 for name in sys.argv[1:]:
  if name in data:convert(name)
