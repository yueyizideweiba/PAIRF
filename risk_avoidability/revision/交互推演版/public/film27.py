"""Render synchronized online BehaviorBench trajectories on the original Waymo map geometry."""
from pathlib import Path
import numpy as np,cv2,os,subprocess,json,hashlib,gzip,sys
from PIL import Image,ImageFont,ImageDraw,ImageColor
from functools import lru_cache
from trace27 import sep
B=Path(__file__).resolve().parent
A=Path(os.getenv('ASSETS27',str(B.parent.parent/'paper/assets')))
cv2.setNumThreads(1)
raw=gzip.decompress((Path(os.getenv('U','/tmp/pub15'))/'raw/6387.json.gz').read_bytes())
assert hashlib.sha256(raw).hexdigest()=='f6e645de96a9017f077aced150d8a1477294be84508452cd39614a0818ff4845'
data=json.loads(raw)
archives=[np.load(B/'traces'/f'6387_idm_{m}.npz') for m in ('without','matched')]
x,y=[a['trace'][:73] for a in archives]
off=archives[0]['off'];assert np.array_equal(off,archives[1]['off'])
o=x[0,0,:2]
yaw=x[0,30,4]
u=np.asarray([np.cos(yaw),np.sin(yaw)])
R=np.column_stack([u,[-u[1],u[0]]])
for k in [0,1,2,4,30]:
 obj=data['objects'][k];assert obj['id']==x[0,k,8]
 p=obj['position'][0]
 assert np.linalg.norm(x[0,k,:2]+off-[p['x'],p['y']])<.001
roads={a['id']:((np.asarray([(p['x'],p['y']) for p in a['geometry']])-off-o)@R,a['map_element_id']) for a in data['roads'] if a['type'] in ('road_edge','road_line')}
colors={81:'#ffca49',19:'#75e2ff',20:'#82f0b2'}
inks={81:'#684409',19:'#16556e',20:'#00634c'}
ink='#10273c';slate='#456176';white='#ffffff'
W,H=1600,936
@lru_cache(32)
def font(n):return ImageFont.truetype('/usr/local/share/fonts/simsun.ttc',n)
def txt(draw,pos,t,n,c=ink,a='lm',stroke=0):draw.text(pos,t,fill=c,anchor=a,font=font(n),stroke_width=stroke,stroke_fill='#102334')
@lru_cache(5)
def pic(key):
 im=Image.open(A/(key+'.png')).convert('RGBA')
 a=np.asarray(im)
 contours,_=cv2.findContours((a[:,:,:3].min(2)<220).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
 z=np.zeros(a.shape[:2],np.uint8);cv2.drawContours(z,[max(contours,key=cv2.contourArea)],0,255,-1)
 im.putalpha(Image.fromarray(z));return im.crop(im.getbbox()).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
def road(center,width,height,scale):
 k=2
 b=Image.new('RGB',(width*k,height*k),'#364952');d=ImageDraw.Draw(b)
 def px(p):
    r=((np.asarray(p)-center)*[scale,-scale]+[width/2,height/2])*k
    return tuple(r.round().astype(int))
 for i in [41,56]:
    a,z=roads[i]
    assert z==15
    a=a[np.argsort(a[:,0])]
    edge=[px(t) for t in a]
    outer=[(edge[-1][0],(height+20)*k if i==41 else -20*k),(edge[0][0],(height+20)*k if i==41 else -20*k)]
    d.polygon(edge+outer,fill='#506963')
    d.line(edge,fill='#afbfaf',width=max(2,round(scale*k*.13)))
 for i in [9,12,13,31,40,47,98,99]:
    a,z=roads[i]
    tone='#d7e1e1' if z!=11 else '#f6cd72'
    w=max(2,round(k*scale*.11))
    if z!=6:
        d.line([px(v) for v in a],fill=tone,width=w)
    else:
        dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]
        for p in np.arange(0,dist[-1],6.5):
            pts=np.array([np.interp([p,p+2.6],dist,v) for v in a.T]).T
            d.line([px(v) for v in pts],fill=tone,width=w)
 return b,px
@lru_cache(280)
def car(key,L,w,scale):
    im=pic(key);r=min(L/im.width,w/im.height)*scale*2
    return im.resize((round(im.width*r),round(im.height*r)),Image.Resampling.LANCZOS)
def scene(s,t,center,width,height,scale,zoom):
 b,px=road(center,width,height,scale);d=ImageDraw.Draw(b)
 for k in (30,0,1):
    c=colors[int(s[t,k,8])]
    pts=[px(p) for p in (s[max(0,t-11):t+1,k,:2]-o)@R]
    if len(pts)>1:d.line(pts,fill=c,width=5 if not zoom else 7)
 for k,h in enumerate(s[t]):
    if h[10] or h[0]<-9000 or h[9]!=1 or h[5]<=0 or h[6]<=0: continue
    identity=int(h[8]);p=(h[:2]-o)@R
    if np.any(np.abs((p-center)*scale)>np.array([width/2,height/2])+scale*5):continue
    L,w=h[5:7];a=h[4]-yaw;v=np.array([np.cos(a),np.sin(a)]);u=np.array([-v[1],v[0]])
    if identity in colors:
        outline=[px(p+i*v*L+j*u*w) for i,j in ((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5),(-.5,-.5))]
        d.line(outline,fill=colors[identity],width=4 if not zoom else 6,joint='curve')
    spr=car({81:'gold',19:'blue',20:'green'}.get(identity,'white'),L,w,scale).rotate(np.degrees(a),expand=True,resample=Image.Resampling.BICUBIC)
    x0,y0=px(p)
    b.paste(spr,(x0-spr.width//2,y0-spr.height//2),spr)
    if identity in colors:
        label=str(identity) if identity!=81 else '自车 81'
        txt(d,(x0,y0),label,51 if zoom else 37,white,'mm',3)
    elif not zoom:
        txt(d,(x0,y0),str(identity),29,white,'mm',2)
 if t in (32,33,34) and not zoom:
    mid=((s[t,2,:2]+s[t,4,:2])*.5-o)@R
    cx,cy=px(mid)
    if 65<cx<width*2-65:
        d.ellipse((cx-153,cy-105,cx+153,cy+105),outline='#ff916a',width=5)
 return b.resize((width,height),Image.Resampling.LANCZOS)
dist=np.stack([sep(s[:,0],s[:,1]) for s in [x,y]])
center_ref=((x[:,0,:2]+y[:,0,:2])/2-o)@R
cx=np.arange(73)*1.02+12
def frame(t):
    b=Image.new('RGB',(W,H),'#f3f6f8');d=ImageDraw.Draw(b)
    d.rectangle((0,0,W,84),fill=ink)
    txt(d,(32,43),'匝道汇入时，前方自车怎样影响后方两车？',36,white)
    txt(d,(W-35,44),f'Waymo 6387　/　IDM 背景　　{t/10:.1f} s',26,'#d6e8f2','rm')
    txt(d,(32,117),'原始道路矢量图与初始车辆位置　｜　控制自车 81，其余车辆在模拟器中独立行驶',25,slate)
    txt(d,(W-35,117),'19 与 20 号车局部放大',25,ink,'rm')
    center=[cx[t],0.];mag=((x[t,0,:2]+y[t,0,:2]+x[t,1,:2]+y[t,1,:2])/4-o)@R
    for i,s in enumerate([x,y]):
        top=147+i*332;c=['#894a2b','#00665b'][i]
        d.rectangle((25,top,1575,top+321),fill='white')
        txt(d,(42,top+27),['去掉新增风险项','保留新增风险项'][i],28,c)
        txt(d,(346,top+27),f'自车速度 {np.linalg.norm(s[t,30,2:4])*3.6:4.1f} km/h',23,ink)
        txt(d,(748,top+27),f'19 号车速度 {np.linalg.norm(s[t,0,2:4])*3.6:4.1f} km/h',23,ink)
        txt(d,(1556,top+27),f'投影净距 {dist[i,t]:.2f} m',25,'#ad4c20' if dist[i,t]<1 else ink,'rm')
        left=scene(s,t,center,1110,266,16,False)
        zz=scene(s,t,mag,426,266,28,True)
        dd=ImageDraw.Draw(left);dd.line((23,241,103,241),width=4,fill=white)
        txt(dd,(114,241),'5 m',19,white,'lm',1)
        b.paste(left,(32,top+51));b.paste(zz,(1152,top+51))
    labels=[(0,'黄色为自车 81，蓝色为后车 19，绿色为从匝道驶来的 20 号车。'),(3,'0.3 s　保留新增项时，自车将跟驰目标设为当前车速。去掉该项时，目标设为 100 km/h。'),(18,'1.8 s　两项候选的自车风险相同。后车 19 与汇入车 20 的接近程度决定了重选结果。'),(32,'两组前方的 21 和 23 号车均在 3.5 s 接触，模拟器随即移除这两辆车。'),(42,'后车 19 跟随自车调整速度，汇入车 20 逐渐驶到 19 号车前方。'),(59,'从上排到下排，19 与 20 的最小投影净距从 0.54 m 增至 0.95 m，低于 1 m 的时长从 1.6 s 降至 0.2 s。')]
    txt(d,(32,849),[v for when,v in labels if when<=t][-1],26,ink)
    txt(d,(32,895),'BehaviorBench 闭环仿真　/　两行同步，车身轮廓按原尺寸绘制。画面中的接触不代表实拍事故。',22,slate)
    txt(d,(1560,895),'半速回放，关键帧停留',22,slate,'rm')
    return b
if __name__=='__main__':
 if '--preview' in sys.argv:
    for t in [0,35,58]:frame(t).save('/dev/shm/pub27/s'+str(t)+'.png')
 else:
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x936','-r','5','-i','-','-an','-pix_fmt','yuv420p','-threads','1','-crf','16','-movflags','+faststart',str(B/'merge6387.mp4')]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for t in range(72):
        z=frame(t)
        if t==58:z.save(B/'merge6387.png')
        for _ in range(12 if t==71 else 5 if t==0 else 3 if t in (34,50,58) else 1):p.stdin.write(z.tobytes())
    p.stdin.close();assert p.wait()==0
