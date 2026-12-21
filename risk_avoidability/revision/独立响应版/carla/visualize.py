"""Project sensor logs onto synchronized CARLA recordings. Traces show past states only."""
import cv2,math,numpy as np,json,gzip,os,sys,subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
@lru_cache(None)
def font(n):
    return ImageFont.truetype(os.environ.get('SONG_FONT','/usr/local/share/fonts/simsun.ttc'),size=int(n),index=0)
def tag(d,x,y,s,color,size=24,anchor='mm',fill='white'):
    xx,yy=round(x),round(y)
    l,t,r,b=d.textbbox((xx,yy),s,font=font(size),anchor=anchor)
    d.rounded_rectangle((l-8,t-6,r+8,b+6),radius=5,fill=color)
    d.text((xx,yy),s,font=font(size),anchor=anchor,fill=fill)
labels='ERTABCDFP'
colors=['#A46800','#15508C','#006D65','#C1371B','#412C52','#485364','#AA4552','#485364','#8F2365']
def tracks(a):
    v=np.array([z['xyz'] for z in a['log']])
    c=a['camera'];f=c['width']/2/math.tan(math.radians(c['fov'])/2)
    x,y,z=v[...,0],v[...,1],v[...,2]
    z+=.84
    if 'ped' in a['spec']:
        walk=np.array([z['walk'][:2] for z in a['log']])
        x=np.c_[x,walk[:,0]];y=np.c_[y,walk[:,1]];z=np.c_[z,np.full(len(z),.9)]
    u=c['width']/2+(y-c['y'])*f/(c['z']-z)
    w=c['height']/2-(x-c['x'])*f/(c['z']-z)
    return np.stack([u,w],-1)
cases={
 'left':(120,[0,1,4,5],(202,334),40,'无保护左转'),
 'occluded':(60,[0,1,7,8],(190,332),36,'厢式车遮挡下的行人横穿'),
 'merge':(182,[0,2,8],(202,-6),39,'汇入后制动让行'),
}
def read_case(name):
    folder=Path('camera')/(name+'0')
    mode='111full' if (folder/'111full.mp4').exists() else '111ego'
    a=json.load(gzip.open(folder/(mode+'.json.gz')))
    return a,cv2.VideoCapture(str(folder/(mode+'.mp4')))
def frame_at(name,idx=None):
    t,ids,(y,x),span,title=cases[name]
    if idx is not None:t=idx
    a,c=read_case(name)
    c.set(1,t)
    ok,img=c.read();assert ok
    raw=tracks(a)
    cfg=a['camera']
    ratio=624/math.tan(math.radians(cfg['fov'])/2)/cfg['z']
    center=np.array([624+(y-cfg['y'])*ratio,480-(x-cfg['x'])*ratio])
    w=720;h=396
    pts=(raw-center)*(w/(ratio*span))+[w/2,h/2]
    s=w/(ratio*span)
    M=np.c_[np.eye(2)*s,[w/2,h/2]-s*center]
    picture=cv2.warpAffine(img,M,(w,h),flags=cv2.INTER_CUBIC)
    frame=Image.fromarray(cv2.cvtColor(picture,cv2.COLOR_BGR2RGB))
    d=ImageDraw.Draw(frame)
    offsets=dict(left={0:(0,87),1:(0,87),4:(-10,-80),5:(-82,-9)},occluded={0:(0,84),1:(0,84),7:(90,0),8:(-90,-75)},merge={0:(0,85),2:(-85,45),8:(58,70)})[name]
    for i in ids:
        p=pts[t,i]
        dx,dy=offsets[i]
        x,y=p+[dx,dy]
        u=p+np.array([dx,dy])*(23 if i==8 else 36)/math.hypot(dx,dy)
        d.line([tuple(u),(x,y)],colors[i],width=3)
        if i==8:
            xx,yy=p
            d.ellipse((xx-17,yy-17,xx+17,yy+17),outline=colors[i],width=4)
        tag(d,x,y,labels[i],colors[i],size=33)
    tag(d,72,33,f'{t/20:.2f} s','#152D41',size=29)
    return frame
if __name__=='__main__' and 'frames' in sys.argv:
    Path('frames').mkdir(exist_ok=True)
    for name in cases:
        img=frame_at(name)
        img.save('frames/'+name+'.png')

def title(name,t):
    steps={
     'left':[(0,'自车接近路口，前方有连续对向来车'),(2.2,'自车在转入对向车道前减速'),(4.6,'自车停车，等待第二辆对向车通过'),(7.3,'自车恢复行驶，向支路左转'),(10.1,'自车与后车选择不同出口'),(14.9,'自车越过通行线，后车继续直行')],
     'occluded':[(0,'厢式车遮挡了行人的初始位置'),(1.8,'行人进入自车视野，自车减速'),(2.75,'后车也开始根据行人位置制动'),(4.9,'自车停在行人前方，对向车也在让行'),(7.2,'行人通过自车路径，自车再次起步'),(10.,'对向车恢复行驶，末车右转'),(13.9,'自车越过通行线，末车驶入支路')],
     'merge':[(0,'自车从支路接近主路'),(2.5,'自车左转并入主路，后车另选出口'),(5.8,'行人开始横穿，自车减速'),(8.95,'末车驶入路口，独立响应前方行人'),(10.1,'自车停在行人前方，末车继续减速'),(11.4,'行人通过后，自车和末车陆续起步'),(15.1,'自车越过通行线，末车驶向同一出口')]
    }
    return [s for stamp,s in steps[name] if stamp<=t][-1]

def describe(log,i):
    why=log['cause'][i]
    if why.startswith('follow'):return '跟随 '+labels[int(why[6:])]
    if why.startswith('conflict'):return '让行 '+labels[int(why[8:])]
    if why.startswith('urgent'):return '近距制动'
    return dict(free='自由行驶',bend='转弯限速',plan='风险制动',yield_='行人让行',walk='行人让行',hold='观察路口',ped='行人让行').get(why,'行人让行')
def movie(name):
    cv2.setNumThreads(1)
    data,video=read_case(name)
    pts=tracks(data)
    logs=data['log']
    ds=cases[name];m=data['spec']['town']
    W,H=1440,826
    cmd=['ffmpeg','-loglevel','error','-y','-threads','1','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-framerate','20','-i','-','-vcodec','libx264','-threads','2','-crf','17','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',name+'.mp4']
    panel=Image.new('RGB',(W,H),'#F5F7F7')
    draw=ImageDraw.Draw(panel)
    draw.rectangle((0,0,1440,83),fill='#10293B')
    draw.text((29,41),ds[-1],font=font(39),anchor='lm',fill='white')
    draw.text((1410,41),'CARLA 0.9.15   /   '+m+'   /   20 Hz',font=font(25),anchor='rm',fill='#DAE8F0')
    draw.text((1039,425),'同步全景',font=font(24),anchor='lm',fill='#143B52')
    draw.line((1039,455,1410,455),fill='#B6CBD4',width=2)
    draw.text((1039,486),'车辆',font=font(22),anchor='lm',fill='#314D5F')
    draw.text((1210,486),'米/秒',font=font(22),anchor='rm',fill='#314D5F')
    draw.text((1245,486),'当前响应',font=font(22),anchor='lm',fill='#314D5F')
    draw.text((1410,767),'自车闭环 · 邻车独立响应',font=font(26),anchor='rm',fill='#23495A')
    center=pts[:,0].copy();center[:,1]-=15.
    if name=='left':center[:,0]-=40
    if name=='occluded':center[:,0]+=23
    if name=='merge':center[:,1]-=22
    scale=2.05
    center[:,0]=np.clip(center[:,0],495/scale+2,1248-495/scale-2)
    center[:,1]=np.clip(center[:,1],300/scale+2,960-300/scale-2)
    out=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for t,log in enumerate(logs):
        ok,img=video.read()
        assert ok
        base=panel.copy()
        rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        small=Image.fromarray(cv2.resize(rgb,(370,285),interpolation=cv2.INTER_AREA))
        base.paste(small,(1040,111))
        v=ImageDraw.Draw(base)
        p=pts[t,0]*[370/1248,285/960]+[1040,111]
        v.ellipse((p[0]-12,p[1]-12,p[0]+12,p[1]+12),outline='#A35400',width=3)
        mat=np.c_[np.eye(2)*scale,[495,300]-scale*center[t]]
        area=cv2.warpAffine(rgb,mat,(990,600),flags=cv2.INTER_CUBIC)
        shot=Image.fromarray(area)
        d=ImageDraw.Draw(shot)
        previous=(pts[max(0,t-33):t+1]-center[t])*scale+[495,300]
        for i in ([1,2]+([8] if len(pts[0])>8 else [])+[0]):
            x,y=previous[-1,i]
            if not (20<x<970 and 20<y<580):continue
            old=previous[:,i]
            rear=old[np.linalg.norm(old-[x,y],axis=1)>(19 if i==8 else 48)]
            if len(rear)>1:d.line(list(map(tuple,rear)),colors[i],width=4)
            if i==8:
                d.ellipse((x-17,y-17,x+17,y+17),outline=colors[i],width=3)
                dx,dy=(35,-55) if y>80 else (35,55)
            else:
                yaw=math.radians(log['xyz'][i][3])
                dx,dy=(78*math.cos(yaw),78*math.sin(yaw))
                if abs(dy)>40:
                    if i==0 and name=='merge':dx,dy=0,78
                    elif name=='occluded':dx,dy=0,78
                    else:dx,dy=0,-78
                if not (24<x+dx<966 and 30<y+dy<570):dx,dy=-dx,-dy
            cx=max(24,min(962,x+dx));cy=max(26,min(570,y+dy))
            d.line([(x+dx*.39,y+dy*.39),(cx,cy)],colors[i],width=3)
            tag(d,cx,cy,labels[i],colors[i],size=26)
        base.paste(shot,(24,111))
        sec=t/20.
        for j in range(3):
            y=544+62*j
            tag(v,1063,y,labels[j],colors[j],size=28)
            v.text((1210,y),f"{log['v'][j]:.1f}",font=font(31),anchor='rm',fill='#162F3E')
            v.text((1245,y),describe(log,j),font=font(27),anchor='lm',fill=colors[j])
            v.line((1040,y+31,1410,y+31),fill='#B6CBD4')
        v.text((24,766),f'{sec:05.2f} s',font=font(31),anchor='lm',fill='#0F6581')
        v.text((183,766),title(name,sec),font=font(29),anchor='lm',fill='#173D56')
        v.rectangle((0,816,1440,825),fill='#DCE4E7')
        v.rectangle((0,816,round(1440*t/(len(logs)-1)),825),fill='#168478')
        if t in {0,ds[0],130,205,320}:base.save('frames/'+name+str(t)+'.jpg',quality=94)
        out.stdin.write(base.tobytes())
    out.stdin.close(); assert out.wait()==0
    print('video',name,flush=True)
if __name__=='__main__' and 'videos' in sys.argv:
    for name in cases:movie(name)
