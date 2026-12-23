"""Project synchronous CARLA camera records and plot the first policy difference."""
from pathlib import Path
import sys,json,gzip,os,subprocess,math,base64,shutil
from functools import lru_cache
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parents[1]
src=Path(os.getenv('PAIR_FILM',root/'closed/camera'))
out=root/'演示'
out.mkdir(exist_ok=True)
cam=root/'closed/camera'
cam.mkdir(exist_ok=True)
cv2.setNumThreads(1)
info={'middle2':(25,69,'前车急刹','左移与制动','右移与制动','sequence'),'crossing4':(50,80,'路口横穿','左移与制动','车道内制动','junction'),'merge7':(45,75,'支路汇入','向右换道','车道内制动','merge7')}
@lru_cache(None)
def font(size):
 return ImageFont.truetype(os.getenv('SONGTI',str(Path.home()/'.fonts/simsun.ttc')),size)
def text(d,xy,label,size=29,color='#101a1c',sw=0):
 d.text(tuple(int(x) for x in xy),label,fill=color,font=font(size),anchor='mm',stroke_width=sw,stroke_fill='white')
def line(d,pts,c,w=4):
 pts=[tuple(int(x) for x in xy)for xy in pts]
 d.line(pts,'white',width=w+2,joint='curve');d.line(pts,c,width=w,joint='curve')
def proj(z):
 raw=np.array([t['xyz'] for t in z['log']])
 c=z['camera']; f=c['width']/2/math.tan(math.radians(c['fov'])/2)/(c['z']-raw[...,2]-.87)
 return np.stack([c['width']/2+(raw[...,1]-c['y'])*f,c['height']/2-(raw[...,0]-c['x'])*f],-1)
def check(n,m):
 def read(f):return json.load(gzip.open(f))
 a=read(src/n/(m+'.json.gz'));b=read(root/'closed/third'/n/(m+'.json.gz'))
 assert a['spec']==b['spec'] and a['boxes']==b['boxes']
 assert [s['info'].get('k')for s in a['log']]==[s['info'].get('k')for s in b['log']]
 pos=lambda z:np.array([s['xyz']for s in z['log']])[:,:,:2]
 ev=lambda z:min([e[0]-z['log'][0]['frame'] for e in z['collisions']]or[136])
 assert ev(a)==ev(b)==(136 if m=='joint' else info[n][1])
 p=np.linalg.norm(pos(a)-pos(b),axis=2)
 assert p[:ev(a)].max()<1e-6 and p.max()<.04
 print(n,m,'first frame of contact',ev(a),'max. XY error before / through contact / whole run (m)',p[:ev(a)].max(),p[:ev(a)+1].max(),p.max())
 d=cam/n;d.mkdir(exist_ok=True)
 if src!=cam:
  for ext in ['json.gz','frames.json']:shutil.copy2(src/n/(m+'.'+ext),d)
 frames=json.loads((d/(m+'.frames.json')).read_text())
 assert frames==list(range(136))
 f=src/n/(m+'.bgra')
 if f.exists():
  raw=np.memmap(f,dtype='u1',mode='r').reshape(-1,920,920,4)
  fp=d/(m+'.mp4')
  subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','bgra','-video_size','920x920','-framerate','20','-i',str(f),'-c:v','libx264','-threads','4','-preset','veryfast','-pix_fmt','yuv420p','-crf','13',str(fp)],check=True)
 cap=cv2.VideoCapture(str(d/(m+'.mp4')))
 rows=[]
 for _ in frames:
  ok,x=cap.read();assert ok;rows.append(x)
 cap.release()
 return a,proj(a),rows
def panel(vid,t,center,scale,w,h,n,static=False):
 z,p,raw=vid
 M=np.c_[np.eye(2)*scale,[w/2,h/2]-scale*np.asarray(center)]
 assert min(center[0]-w/2/scale,center[1]-h/2/scale)>-1
 assert max(center[0]+w/2/scale,center[1]+h/2/scale)<921
 img=Image.fromarray(cv2.cvtColor(cv2.warpAffine(raw[t],M,(w,h),flags=cv2.INTER_CUBIC),cv2.COLOR_BGR2RGB))
 loc=(p-center)*scale+np.array([w/2,h/2])
 d=ImageDraw.Draw(img)
 names=['自车 E','X','Y','A','B','C']
 colors=['#9f5400','#922629','#073975','#00564c','#393e43','#324962']
 r=22*scale
 for i in (0,1,2):
  v=loc[max(t-36,0):t+1,i]
  if not len(v):continue
  mask=np.ones(len(v),bool)
  for xy in loc[t]:mask&=(np.linalg.norm(v-xy,axis=1)>1.13*r)
  ids=np.where(mask)[0]
  for seq in np.split(ids,np.where(np.diff(ids)>1)[0]+1):
   if len(seq)>1:line(d,v[seq],colors[i],5 if static else 3)
 fsize=45 if static else 25
 occ=[]
 for i in [0,2,1,3,4,5]:
  xy=loc[t,i]
  if (xy<0).any() or xy[0]>w or xy[1]>h:continue
  if i==0:side=1 if n!='merge7' else -1
  elif i==2:side=-1 if n!='merge7' else 1
  elif i==1:side=-1 if n=='middle2' else 1
  else:side=1 if xy[0]>w/2 else -1
  half=(1.56 if i==0 else .45)*fsize
  opts=[]
  for sign in [side,-side]:
   for delta in [0,-.55,.55,-1.1,1.1,-1.75,1.75]:
    point=np.clip(xy+[sign*(half+.99*r),delta*r],[half+5,fsize*.61],[w-half-5,h-.61*fsize])
    gap=np.abs(loc[t]-point)
    score=1000*np.sum((gap[:,0]<half+0.59*r)&(gap[:,1]<.56*fsize+1.06*r))+abs(delta)+.4*(sign!=side)
    end=point-[sign*half,0]
    gg=np.min(np.linalg.norm((np.linspace(.12,.94,15)[:,None,None]*(end-xy)[None,None,:]+xy-loc[t])[:,np.arange(6)!=i],axis=2))
    score+=20*(gg<.83*r)+35*(abs(end[0]-xy[0])<.6*r)
    for xx,yy,hh in occ:score+=1000*(abs(xx-point[0])<hh+half and abs(yy-point[1])<1.25*fsize)
    opts.append((score,point,end))
  _,mark,end=min(opts,key=lambda x:x[0]);occ.append((*mark,half))
  dr=end-xy
  if np.linalg.norm(dr)>.58*r:line(d,[xy+dr*min(.96,.54*r/np.linalg.norm(dr)),end],colors[i],3 if static else 2)
  text(d,mark,names[i],fsize,colors[i],4 if static else 2)
 return img
def make(n):
 t0,stop,title,left,right,stem=info[n]
 vids=[check(n,m)for m in ['nop','joint']]
 a,b=vids
 assert (a[1][:t0+1]==b[1][:t0+1]).all()
 choices=[u[0]['log'][t0]['info']for u in vids]
 ind=[c['induced'][c['k']]for c in choices]
 print('decision',t0/20,ind)
 w,h=830,770
 img=Image.new('RGB',(3*w+36,h+87),'white');d=ImageDraw.Draw(img)
 for col,(v,t,label)in enumerate([(a,t0,'(a) 共同观测'),(a,stop,'(b) 只计共同项'),(b,stop,'(c) 分开取峰')]):
  if col==0:
   pts=v[1][t,:3]
   center=(pts.min(0)+pts.max(0))/2
   scale=min(2.18,(h-155)/np.ptp(pts[:,1]))
  else:
   pts=np.vstack([u[1][t,:3] for u in vids])
   center=(pts.min(0)+pts.max(0))/2
   center[1]+=34 if n=='middle2' else 15
   scale=2.42
  pic=panel(v,t,center,scale,w,h,n,True)
  x=col*(w+18);img.paste(pic,(x,0))
  text(d,(x+w/2,h+47),f'{label}  {t/20:.2f} s',47)
 path=out/n
 img.save(path.with_suffix('.png'),dpi=(380,380))
 img.save(path.with_suffix('.pdf'),resolution=380.)
 path.with_suffix('.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{img.width}" height="{img.height}"><image width="{img.width}" height="{img.height}" xlink:href="data:image/png;base64,{base64.b64encode(path.with_suffix(".png").read_bytes()).decode()}"/></svg>')
 fp=out/(n+'.mp4')
 enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','900x650','-framerate','20','-i','-','-c:v','libx264','-crf','15','-threads','4','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(fp)],stdin=subprocess.PIPE)
 for t in range(136):
  frame=Image.new('RGB',(900,650),'white');d=ImageDraw.Draw(frame)
  for i,v in enumerate(vids):
   ti=t if i==1 else min(t,stop)
   cn=np.array(v[1][ti,0]);cn[0]=v[1][0,0,0]+(-15 if n=='crossing4' else 0)
   scale=1.18
   cn[1]=np.clip(cn[1]-5,536/2/scale,919-536/2/scale)
   pic=panel(v,ti,cn,scale,446,536,n)
   x=454*i;frame.paste(pic,(x,48))
   label=['(a) 只计共同项','(b) 分开取峰'][i]
   text(d,(x+223,24),label+'    '+f'{ti/20:4.2f} s',26)
   if t<t0:note=title+'　两种策略输入相同'
   elif i==0 and t>=stop:note='E 与 Y 接触　停在首碰帧'
   elif t>stop:note='E 与各车保持分离'
   else:note=f'{t0/20:.2f} s  {[left,right][i]}　P = {ind[i]:.3f}'
   text(d,(x+223,616),note,23,'#811b20' if t>=stop and i==0 else '#192e39')
  enc.stdin.write(frame.tobytes())
  if t in (t0,stop):frame.save(out/(n+('_impact' if t==stop else '_decision')+'.png'))
 for _ in range(23):enc.stdin.write(frame.tobytes())
 enc.stdin.close();assert enc.wait()==0
 subprocess.run(['ffmpeg','-v','error','-y','-i',str(fp),'-filter_complex_threads','1','-filter_complex','[0:v]fps=10,split[x][y];[x]palettegen=stats_mode=diff:max_colors=192[pal];[y][pal]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle','-loop','0',str(fp.with_suffix('.gif'))],check=True)
if __name__=='__main__':
 for n in sys.argv[1:] or info:make(n)
