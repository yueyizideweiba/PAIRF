from pathlib import Path
import os,json,gzip,numpy as np,sys,cv2,subprocess,shapely as sh,math
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
root=Path(os.environ['ROOT'])
sys.path.insert(0,str(root/'code'))
from camera_lean import proj,footprint
cv2.setNumThreads(1)
# case id, source, title, comparisons, first divergence, still time(s)
cases={
 '10':('close_middle31','相邻车道前车间距对避让方向的影响',['lean','margin'],30,[68]),
 '01':('weak47','前车急刹时的制动与换道方向', ['no_steer','only_primary','lean'],30,[59,95]),
 '02':('confirm3_crossing6','横穿车辆减速时的车道选择',['strict','lean'],55,[83]),
 '03':('confirm1_merge7','支路汇入后的制动与换道',['joint','lean'],45,[77]),
 '04':('confirm1_left1','对向左转冲突中的自车卷入',['no_gap','lean'],50,[88]),
 '05':('confirm1_middle3','快速后车接近时的换道方向',['only_primary','lean'],30,[55]),
 '06':('confirm1_middle6','前车急刹时的联合机动',['no_steer','lean'],30,[128]),
 '07':('third_middle2','原急刹场景的三种避让选择',['joint','lean','margin'],25,[88]),
 '08':('third_merge7','原汇入场景的制动时机',['joint','lean'],45,[70]),
 '09':('third_crossing4','原横穿场景的车道选择',['joint','lean'],70,[100])
}
names={'lean':'本文方法','margin':'动态间距试验','joint':'主冲突优先','no_steer':'仅制动','only_primary':'仅按前车风险排序','no_gap':'去掉换道间距检查','strict':'去掉本车道复核'}
dark='#192a39';blue='#003e85';red='#9b251d';green='#005645';label=['E','X','Y','A','B','C'];colors=['#754400',red,blue,green,'#303945','#364c69']
@lru_cache(None)
def font(size,roman=False):
 return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf' if roman else os.environ.get('SONGTI',str(Path.home()/'.fonts/simsun.ttc')),size)
def txt(d,at,s,fs,c=dark,outline=0,roman=False):
 d.text(tuple(map(int,at)),s,fill=c,font=font(fs,roman),anchor='mm',stroke_width=outline,stroke_fill='#ffffff')
def read(cam,m):
 path=Path('camera')/cam/m
 if m=='margin': path=Path('altcam')/cam/'lean'
 if cam=='close_middle31':path=Path('closecam')/('trial' if m=='margin' else 'orig')/cam/'lean'
 d=json.load(gzip.open(str(path)+'.json.gz'));l=d['log']
 v=cv2.VideoCapture(str(path)+'.mp4', cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS,1])
 assert v.isOpened()
 frames=np.stack([v.read()[1] for _ in range(136)])
 assert not v.read()[0];v.release()
 poly=footprint([r['xyz'] for r in l],d['boxes'])
 gaps=sh.distance(poly[:,:1],poly[:,1:])
 events={}
 for f,x,y,_ in d['collisions']:events.setdefault(''.join(sorted((x,y))),f-l[0]['frame'])
 return dict(log=l,cam=d['camera'],pixels=proj(d),frames=frames,gaps=gaps,events=events,m=m,spec=d['spec'])
def endframe(v):
 return min([f for p,f in v['events'].items() if 'E' in p]+[135])
def center(vs,k,t,w,h,static=False):
 # Identical metric scale and field of view at the same time in every panel.
 points=np.stack([v['pixels'][t,0] for v in vs])
 mid=points.mean(0); yy=mid[1];xx=mid[0]
 junc=k in ('02','04','09')
 if junc:
  xx=484.
  yy=0.58*yy+.42*423
 elif k in ['03','08']:
  xx=437+23*min(1.,t/35)
  yy=yy-24
 else:
  xx=480; yy=yy-24
 height=347 if junc else 368
 if static:height=252 if junc else 271
 if k in ('06','07') and t>=42:
  yy+=24*min(1.,(t-42)/35);yy+=((points[:,1].max()+points[:,1].min())*.5-points[:,1].mean())*min(1.,(t-42)/35)
  height=max(height,points[:,1].max()-points[:,1].min()+108.)
 if k in ('03','08','05','06') and static and t<=45:
  trio=vs[0]['pixels'][t,:3,1];yy=.5*(trio.max()+trio.min())
  height=max(height,trio.max()-trio.min()+108.)
 if k=='09' and static and t>85:xx=539; height=285
 if k=='05' and static and t==55: height=305
 if k=='10' and static and t==30:height=360;yy+=15
 if k=='01' and static and t<=60:height=330; yy-=23
 if k=='01' and static and t>60:height=294; yy+=8
 if k=='07':height=max(height,(points[:,1].max()-points[:,1].min())+154)
 if k=='01' and t>=85:height=max(height,272)
 if k=='01' and static and t==59:height=258;yy+=26
 if k in ('04','02','09') and t<35:
  yy+=max(0,1-t/35)*17
 if k=='04' and static:yy=429
 if k=='02' and static:xx=507
 scale=h/height;half=np.array([w,h])/(2*scale)
 p=np.clip(np.array([xx,yy]),half+.9,919-half)
 return p,scale
def photo(v,k,t,view,w,h,st=False,marks=True):
 p,scale=view;xy=v['pixels'];loc=(xy-p)*scale+[w/2,h/2]
 a=np.c_[np.eye(2)*scale,[w/2,h/2]-scale*p]
 img=Image.fromarray(cv2.warpAffine(v['frames'][t],a,(w,h),flags=cv2.INTER_CUBIC)[:,:,::-1])
 if not marks:return img
 d=ImageDraw.Draw(img);pts=loc[t]
 c=v['cam'];rv=2.5*460/math.tan(math.radians(c['fov'])/2)/(c['z']-1.5)*scale
 junc=k in ('02','04','09')
 def hid(q):return (q[1]>665 and junc)
 def line(seq,col,th):
  seq=list(map(tuple,seq))
  d.line(seq,fill='white',width=th+(3 if st else 2),joint='curve');d.line(seq,fill=col,width=th,joint='curve')
 for i in [1,2,0]:
  idx=np.arange(max(0,t-38),t+1);track=loc[idx,i]
  ok=(np.linalg.norm(track[:,None]-pts[None],axis=2).min(axis=1)>rv*1.12)
  if junc:ok&=xy[idx,i,1]<662
  ids=np.flatnonzero(ok)
  for b in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1):
   if len(b)>1:line(track[b],colors[i],(6 if st else 3) if i==0 else (4 if st else 2))
 # Put labels outside all car boxes, close to the same side of the lane over time.
 fs=round(w*(.060 if st else .054))
 occupied=[];mer=k in ('03','08')
 for i in [0,2,1,3,4,5]:
  x,y=pts[i];pos=np.array([x,y])
  if hid(xy[t,i]) or x<4 or x>w-4 or y<6 or y>h-6:continue
  side=([-1,1,1,-1,1,1] if mer else [1,-1,-1,1,-1,-1])[i]
  if junc and i==1:side=1 if x>w*.48 else -1
  if junc and i==3:side=1
  if not junc and not mer and i==1:side=-1
  if k=='04' and i==1:side=1
  if i==0 and mer and y<pts[2,1]-2*rv:side=-1
  fs2=fs if i<=2 else round(fs*.84)
  opts=[]
  for sg in (side,-side):
   for factor in (1.,1.6,2.3):
    for delta in ([0,-.55,.55,-1.15,1.15] if factor==1 else [0,-1,1]):
     p2=np.clip(pos+[sg*(rv*factor+.62*fs2),rv*delta],[fs2*.62,fs2*.72],[w-.62*fs2,h-.72*fs2])
     diff=np.abs(p2-pts)
     penalty=1200*((diff[:,0]<.77*rv+.5*fs2)&(diff[:,1]<rv*1.08+fs2*.53)).sum()
     for a2 in occupied:
      if np.linalg.norm(p2-a2)<fs*1.23:penalty+=2000
     penalty+=float(np.linalg.norm(p2-pos))/rv+.6*(sg!=side)+abs(delta)*.32
     length=np.linalg.norm(p2-pos)
     if length<(.98 if not (junc and i==1) else 1.38)*rv:penalty+=110
     along=pos+np.linspace(.18,.96,8)[:,None]*(p2-pos)
     penalty+=40*(np.min(np.linalg.norm(along[:,None,:]-np.delete(pts,i,axis=0)[None,:,:],axis=2))<rv*.65)
     opts.append((penalty,p2))
  pen,q=min(opts,key=lambda x:x[0])
  if pen>1000 and i>2:continue
  occupied.append(q)
  delta=q-pos;dist=np.linalg.norm(delta)
  if dist>.83*rv:
   line([pos+delta*.52*rv/dist,q-delta*.45*fs2/dist],colors[i],3 if st else 2)
  txt(d,q,label[i],fs2,colors[i],4 if st else 2,True)
 return img
def action(v,t):
 q=v['log'][min(t,134)//5*5]['info']; y=q['target'];b=q['brake']
 steer='本车道' if y==0 else '目标左道' if y<0 else '目标右道'
 return steer+('　制动请求 %.1f m/s²'%b if b else '　巡航调速')
def impact(v,u):
 e=v['events']
 return '、'.join('–'.join(p) for p in e if e[p]<=u)
def describe(k,v,t,idx):
 row=v['log'][t]
 sp=row['v'][0];gst=v['gaps'][t];e=impact(v,t)
 if e and 'E' in e:
  return ('X–Y 接触后，E 与 Y 接触' if k=='04' else '%s 接触'%('E–Y' if 'E–Y' in e else 'E–X'), '定格于 %.2f s'%(t/20),red)
 if k=='04' and t>=78:return ('X–Y 接触　E 尚未卷入' if not idx else 'X–Y 接触　E 未卷入','E 车速 %.1f m/s　E–Y 净距 %.2f m'%(sp,gst[1]),dark)
 if k=='01' and idx==1 and 50<=t<59:
  return ('Y 已针对 E 制动','Y 车速 %.1f m/s　E–Y 净距 %.2f m'%(row['v'][2],gst[1]),blue)
 t2=action(v,t)
 j=0 if (k=='01' and idx==0 or k=='06') else 1
 if k=='08':j=0
 line='E 车速 %.1f m/s　E–%s 净距 %.2f m'%(sp,'XY'[j],gst[j])
 if k=='07' and gst[1]<.55:line='Y 车速 %.1f m/s　E–Y 净距 %.2f m'%(row['v'][2],gst[1])
 if k=='07' and t==62 and idx==1:line='E–X 包围框相交，传感器未报接触'
 if k=='01' and 30<=t<35:
  q=v['log'][30]['info']; px,py=q['by_pair'][q['k']][:2]
  line=f'预测分值　X {px:.3f}　Y {py:.3f}'
 if k=='02' and 55<=t<60:
  q=v['log'][55]['info']; risk=q['score'][q['k']]
  line=f'多车风险分值 {risk:.3f}'
 if k=='10' and 30<=t<35:line=['当前间距检查排除右移','动态间距检查保留右移'][idx]
 if k=='07' and 30<=t<35:
  line=['已启动右移','右移被间距条件排除','检查制动后的可用间距'][idx]
 if k=='01' and 59<=t and idx==2 and t<=72:
  line='E–X 净距 %.2f m　E–Y 净距 %.2f m'%(gst[0],gst[1])
 if k in ('02','04','09') and v['pixels'][t,0,1]>665:line='E 正从高架桥下驶出'
 return t2,line,dark
def video(k,vs,out):
 n,title,ms,t0,st=cases[k];nc=len(ms)
 w,h=(486,620) if nc==3 else (540,620)
 W=(w+12)*nc-12;H=h+160
 p=out/(k+'.mp4')
 f=subprocess.Popen(['ffmpeg','-v','error','-y','-threads','1','-filter_threads','1','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{W}x{H}','-framerate','20','-i','-','-c:v','libx264','-crf','15','-threads','2','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(p)],stdin=subprocess.PIPE)
 for t in range(136):
  img=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(img)
  for i,v in enumerate(vs):
   left=i*(w+12);x=left+w/2;u=min(t,endframe(v))
   im=photo(v,k,u,center(vs,k,u,w,h),w,h)
   img.paste(im,(left,53))
   name=names[ms[i]]
   if k=='10' and i==0:name='当前控制器'
   if k in ('07','08','09') and i<2:name=['原控制器','当前控制器'][i]
   txt(d,(x,26),'(%s) %s　 %.2f s'%('abc'[i],name,u/20),27)
   a,b,col=describe(k,v,u,i)
   txt(d,(x,h+84),a,25,col);txt(d,(x,h+128),b,22,dark)
  raw=img.tobytes()
  count=1
  if t==t0:count=27
  if t in st:count=13
  if k=='01' and t==50:count=17
  if k=='07' and t==30:count=21
  if t==135:count=25
  for _ in range(count):f.stdin.write(raw)
 f.stdin.close();assert f.wait()==0
 args=['ffmpeg','-v','error','-y','-threads','1','-filter_complex_threads','1','-i',str(p),'-filter_complex',f'fps=10,scale={1060 if nc==3 else 850}:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=224[pal];[b][pal]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle','-loop','0',str(out/(k+'.gif'))]
 subprocess.run(args,check=True)
def still(k,vs,out):
 n,title,ms,t0,st=cases[k]
 if k=='01':
  # Two rows. At the second timestamp, keep the initial E–Y contact on panel (b).
  w=750;h=780;W=w*3+36
  img=Image.new('RGB',(W,2*h+285),'white');d=ImageDraw.Draw(img)
  for j,ts in enumerate([50,95]):
   for i,v in enumerate(vs):
    u=min(ts,endframe(v));lx=(w+18)*i;ty=86+j*(h+90)
    if j==0:txt(d,(lx+w/2,43),'(%s) %s'%('abc'[i],names[v['m']]),48)
    im=photo(v,k,u,center(vs,k,u,w,h,True),w,h,True);img.paste(im,(lx,ty))
    s=[['2.50 s　E 保持车道制动','2.50 s　E 左移，Y 开始制动','2.50 s　E 右移，Y 保持车道'],['4.75 s　E–X 接触','2.95 s　E–Y 接触','4.75 s　E 从 X 右侧通过']][j][i]
    txt(d,(lx+w/2,ty+h+40),s,42,red if i<2 and j==1 else dark)
  img=img.crop((0,0,W,2*h+262))
 else:
  ts=st[0];w=804;h=820
  labels={
   '10':['当前控制器　左移后 E–Y 接触','动态间距试验　右移并制动'],
   '02':['本车道复核关闭　E–Y 接触','保留本车道制动　Y 并行通过'],
   '03':['右移并制动　E–Y 接触','本车道制动　Y 从右侧通过'],
   '04':['取消间距检查　E 卷入碰撞','保留间距检查　E 未卷入碰撞'],
   '05':['左移　E–Y 接触','右移减速　避开 Y'],
   '06':['仅制动　E–X 接触','制动并右移　E 驶过 X'],
   '07':['原控制器　右移制动','当前控制器　左移','动态间距试验　右移制动'],
   '08':['原控制器　原车道减速','当前控制器　原车道减速'],
   '09':['原控制器　左移','当前控制器　原车道通过']}[k]
  panels=[(vs[0],t0,'分歧时刻',True)]+[(v,ts,labels[i],False)for i,v in enumerate(vs)] if len(ms)==2 else [(v,ts,labels[i],False)for i,v in enumerate(vs)]
  img=Image.new('RGB',(w*3+40,h+142),'white');d=ImageDraw.Draw(img)
  for j,(v,u,s,first) in enumerate(panels):
   lx=(w+20)*j
   im=photo(v,k,u,center(vs,k,u,w,h,True),w,h,True);img.paste(im,(lx,0))
   txt(d,(lx+w/2,h+39),f'({"abc"[j]})  {u/20:.2f} s',44)
   txt(d,(lx+w/2,h+104),s,43)
 img.save(out/(k+'.png'),dpi=(350,350))
 img.thumbnail((1280,1120),Image.Resampling.LANCZOS);img.save(out/(k+'.jpg'),quality=90)
def make(k,fast):
 n,title,ms,t0,st=cases[k];vs=[read(n,m)for m in ms];out=Path('media');out.mkdir(exist_ok=True)
 assert all(v['cam']==vs[0]['cam'] and v['spec']==vs[0]['spec'] for v in vs)
 for v in vs[1:]:
  assert all(x['xyz']==y['xyz'] for x,y in zip(v['log'][:t0+1],vs[0]['log'][:t0+1]))
 still(k,vs,out)
 if not fast:video(k,vs,out)
 print(k,'done',flush=True)
if __name__=='__main__':
 for i in sys.argv[1:]:
  if i!='--fast':make(i,'--fast' in sys.argv)
