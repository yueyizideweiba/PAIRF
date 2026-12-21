from visualize import *
from check import footprint
import shapely
cv2.setNumThreads(1)
Z=Path('example/left1')
sources=[];logs=[];pts=[];gaps=[]
for mode in ('101full','111full'):
 a=json.load(gzip.open(Z/(mode+'.json.gz')))
 ref=json.load(gzip.open(Path('raw/left1')/(mode+'.json.gz')))
 joint=226 if mode=='101full' else 361
 err=np.max(np.abs(np.array([z['xyz'] for z in a['log'][:joint]])-np.array([z['xyz'] for z in ref['log'][:joint]])))
 print('difference',mode,err)
 logs.append(a['log']);pts.append(tracks(a))
 sources.append(cv2.VideoCapture(str(Z/(mode+'.mp4'))))
 events=a['collisions']
 if events:assert events[0][0]-a['log'][0]['frame']==225
 xyz=np.array([t['xyz'] for t in a['log']])
 poly=footprint(xyz,a['boxes'])
 gaps.append(shapely.distance(poly[:,4],poly[:,5]))
 print('B-C min',np.min(gaps[-1]))
W,H=1440,730
cmd=['ffmpeg','-loglevel','error','-y','-threads','1','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-framerate','20','-i','-','-vcodec','libx264','-threads','2','-crf','17','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart','timing.mp4']
out=subprocess.Popen(cmd,stdin=subprocess.PIPE)
for t in range(361):
 dest=Image.new('RGB',(W,H),'#F5F7F7')
 top=ImageDraw.Draw(dest)
 top.rectangle((0,0,W,66),fill='#10293B')
 top.text((22,33),'同一起点，不同制动时机的连锁反应',font=font(31),anchor='lm',fill='white')
 top.text((1416,33),f'CARLA   /   Town01     {t/20:05.2f} s',font=font(29),anchor='rm',fill='#FFFFFF')
 for k,video in enumerate(sources):
    ok,img=video.read();assert ok
    s=1.83
    center=np.array([622.,311.])
    M=np.c_[np.eye(2)*s,[345,210]-s*center]
    crop=cv2.warpAffine(img,M,(690,420),flags=cv2.INTER_CUBIC)
    pic=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
    d=ImageDraw.Draw(pic)
    for i,delta in [(0,(16,-64)),(4,(-72,-32)),(5,(-62,48))]:
        p=(pts[k][t,i]-center)*s+[345,210]
        if not (10<p[0]<680 and 10<p[1]<410):continue
        x,y=p+delta;x=min(655,max(25,x));y=min(389,max(24,y))
        d.line([tuple(p+np.array(delta)*.46),(x,y)],fill=colors[i],width=3)
        tag(d,x,y,labels[i],colors[i],size=26)
    x0=20+710*k
    dest.paste(pic,(x0,124))
    top.text((x0,96),['仅即时制动候选','增加 0.30、0.60 s 后制动候选'][k],font=font(26),anchor='lm',fill='#11384A')
    a=logs[k][t]
    for u,i in enumerate((0,4,5)):
        xx=x0+23+216*u
        tag(top,xx,584,labels[i],colors[i],size=24)
        top.text((xx+29,584),f"{a['v'][i]:.1f} m/s",font=font(27),fill='#15374A',anchor='lm')
    text=f"B、C 包围盒净距   {gaps[k][t]:.2f} m"
    if k==0 and t>=225:text="11.25 s，碰撞传感器记录 B、C 接触"
    top.text((x0,637),text,font=font(26),anchor='lm',fill='#A13415' if k==0 and t>=225 else '#155665')
 cap="E 的减速过程影响 B 的到达时间，C 从支路进入同一条车道。"
 if t>=160:cap="B 与 C 在路口相互让行。左图两车近乎同时重启，右图 C 先行。"
 if t>=271:cap="两种方案都未在 18 秒内通过。此处仅改变候选制动时机。"
 top.text((20,697),cap,font=font(27),anchor='lm',fill='#15374A')
 if t in [80,160,225,259,330]:dest.save('frames/timing'+str(t)+'.jpg',quality=94)
 out.stdin.write(dest.tobytes())
out.stdin.close();assert out.wait()==0
