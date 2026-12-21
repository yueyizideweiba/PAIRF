"""A single disclosed stress setting from the 1,152 interactive histories."""
import json
import subprocess
import numpy as np
from PIL import Image,ImageDraw
from film import BASE,S,W,H,ink,muted,rust,teal,paper,line,rect,text,stroke,mark,vehicle,p

cfg=17
rows=json.loads((BASE/'viewer-data.js').read_text()[len('const cases='):-2])
pair=[rows[f'8676.{cfg}.{method}.11.1'] for method in ['pairf','recover']]
frames=[np.cumsum(row['data'],axis=0)*.001 for row in pair]
assert pair[0]['overlap']=='EF' and pair[1]['overlap']==''
assert len(frames[0])==44 and len(frames[1])==96
off=min(z[:,2].min() for z in frames)-10.1
scale=1072/(max(z[:,1].max() for z in frames)+5.6-off)
xpos=lambda x:53+scale*(x-off)
colors=[rust,teal]

def frame(t):
    im=Image.new('RGB',(S*W,S*H),paper)
    d=ImageDraw.Draw(im)
    rect(d,0,0,W,99,ink)
    text(d,35,34,'100-Car   |   事故 8676',31,'white',heavy=True)
    text(d,35,74,'自车接管延迟 1.1 s   /   后车自主跟驰与制动',20,'#c5d8e3')
    text(d,548,34,'同一反应延迟，首次制动力能否改变结局？',30,'white')
    text(d,548,74,'真实事故初态   ·   模拟后车   ·   仅控制自车',21,'#c5d8e3')
    text(d,1404,33,'%.2f s'%t,34,'white','rm',True)
    text(d,1404,74,'前车轨迹重建' if t<=3.5 else '模拟外推阶段',21,'#c5d8e3','rm')
    for j,y in enumerate((214,424)):
        r=pair[j]
        track=frames[j]
        at=min(t,(len(track)-1)/10.)
        i=min(int(round(at*10)),len(track)-1)
        vals=[float(np.interp(at,np.arange(len(track))*.1,col)) for col in track.T]
        x,xf,xr,v,vr,a,ar,gf,gr=vals
        stop=j==0 and t>=4.3
        color=colors[j]
        rect(d,35,y-74,1148,y+76,'#394650')
        for yy in (y-68,y+70):
            stroke(d,(35,yy,1148,yy),'#c2cbcc',2)
        for m in range(-21,25,3):
            x0=max(37,xpos(m));x1=min(1145,xpos(m+1.2))
            if x1>x0:stroke(d,(x0,y+56,x1,y+56),'#a5b0b7',2.8)
        text(d,37,y-94,['原始自车策略','附加停车余量检查'][j],25,color,heavy=True)
        sent=t>=1.6
        text(d,289,y-94,('首条请求  %d m/s²'%[2,6][j]) if sent else '等待下发',21,muted)
        if stop:
            status='4.30 s  前向交叠，停止推演'
        elif t>=r['aeb']/10:
            status='后车已自主触发紧急制动'
            if t>=7.5 and v<.01:status='自车已停，前后仍分离'
        elif t>=2.7:
            status='自车制动已生效'
        elif t>=1.6:
            status='指令排队中，驾驶员仍在操纵'
        else:status='根据观测重选'
        text(d,1145,y-94,status,21,color,'rm')
        for name,pos,txt in [('white',xr-6.9,'模拟后车'),('gold',x-2.3,'自车 E'),
                             ('blue',xf+2.3,'前车 172')]:
            car=vehicle(name,scale)
            px=xpos(pos)
            im.paste(car,(p(px)-car.width//2,p(y+4)-car.height//2),car)
            text(d,px,y-54,txt,20,'white','mm',True)
        if ar<-.1:
            stroke(d,(xpos(xr-9.2),y-14,xpos(xr-9.2),y+21),'#ff805f',4)
        if a<-.1 and v>.01:
            stroke(d,(xpos(x-4.6),y-14,xpos(x-4.6),y+21),'#ff805f',4)
        if stop:stroke(d,(xpos(xf),y-34,xpos(xf),y+41),'#ff8562',5.8)
        for k,(lab,val) in enumerate([('前距','交叠' if stop else '%.2f m'%gf),
                                      ('后距','%.2f m'%gr),('自车','%.2f m/s'%v)]):
            text(d,1175,y-48+k*49,lab,22,muted)
            text(d,1398,y-48+k*49,val,27,color if k==0 else ink,'rm',k==0)
        if j==0:stroke(d,(36,y+88,1404,y+88),line,.9)
    text(d,37,536,'前向距离  /  m',24,ink,heavy=True)
    for j,(xx,lab) in enumerate([(305,'原策略'),(472,'检查停车余量')]):
        stroke(d,(xx,536,xx+43,536),colors[j],3)
        mark(d,xx+21,536,4,colors[j])
        text(d,xx+53,536,lab,21,colors[j])
    xa,xb,ya,yb=80,850,719,570
    tx=lambda s:xa+(xb-xa)*s/9.5
    ty=lambda g:ya-(ya-yb)*g/12.
    rect(d,tx(3.5),yb,tx(9.5),ya,'#e5edec')
    for i in range(4):
        yy=ty(i*4)
        stroke(d,(xa,yy,xb,yy),line,.85)
        text(d,xa-11,yy,str(i*4),17,muted,'rm')
    for i in [0,1.6,2.7,3.5,5,6.5,8,9.5]:
        text(d,tx(i),742,str(i),18,muted,'mm')
    text(d,867,742,'s',18,muted)
    text(d,tx(3.5)+12,yb+19,'前车停止后的模拟区间',18,muted)
    for tm in (1.6,2.7,3.5):
        for h in range(ya,yb,-10):stroke(d,(tx(tm),h,tx(tm),h-4),'#6b7d83',1.2)
    for j,z in enumerate(frames):
        pts=[]
        for i,gap in enumerate(z[:,7]):
            if i*.1>t+.001:break
            pts.extend([tx(i*.1),ty(gap)])
        if len(pts)>2:stroke(d,pts,colors[j],4 if not j else 2.4)
        mark(d,pts[-2],pts[-1],4.7,colors[j],'white')
    stroke(d,(892,520,892,757),line)
    text(d,923,537,'独立后车设定',24,ink,heavy=True)
    for j,(label,value) in enumerate([('IDM 跟驰滞后','1.0 s'),('期望车头时距','1.0 s'),
                                       ('减速度上限','3 m/s²'),('前向观测','前方两辆车')]):
        text(d,926,586+j*44,label,21,muted)
        text(d,1399,586+j*44,value,22,ink,'rm')
    stroke(d,(35,775,1405,775),line)
    text(d,36,804,'道路与车身为示意。前车按记录重建至 3.5 s，随后停住。后车从初态自主响应，两组共享参数。',19,muted)
    text(d,1400,804,'反事实仿真，非事故录像',20,muted,'rm')
    return im.resize((W,H),Image.Resampling.LANCZOS)

def write():
    path=BASE/'response8676'
    frame(6.2).save(path.with_suffix('.png'))
    fps=20
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-s',f'{W}x{H}',
         '-pix_fmt','rgb24','-framerate',str(fps),'-i','-','-an','-vcodec','libx264','-threads','2',
         '-crf','17','-preset','fast','-movflags','faststart','-pix_fmt','yuv420p',str(path.with_suffix('.mp4'))]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for n in range(191):
        im=frame(n/fps)
        p.stdin.write(im.tobytes())
    for _ in range(30):p.stdin.write(im.tobytes())
    p.stdin.close()
    assert p.wait()==0
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(path.with_suffix('.mp4')),
                    '-filter_complex_threads','2','-filter_complex',
                    'fps=10,scale=1080:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4',
                    '-loop','0',str(path.with_suffix('.gif'))],check=True)
if __name__=='__main__':
    write()
