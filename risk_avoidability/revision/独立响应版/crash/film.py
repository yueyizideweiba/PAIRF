"""Parallel views of the measured crash and the ego-only braking counterfactual.

The drawings share a stationary longitudinal axis. Vehicle silhouettes represent
tracked radar reflectors, not camera views. Smoothing is restricted to display.
"""
from pathlib import Path
from functools import lru_cache
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw,ImageFont

BASE=Path(__file__).resolve().parent
FONT=os.environ.get('SIMSUN',str(Path.home()/'.fonts'/'simsun.ttc'))
S=2
W,H=1440,836
ink='#182d43'
muted='#465b6c'
rust='#a63b23'
teal='#006960'
blue='#096492'
paper='#f6f8f8'
line='#c2cdd0'

@lru_cache(None)
def font(size):
    return ImageFont.truetype(FONT,round(size*S))

def p(x):return round(x*S)

def rect(draw,x1,y1,x2,y2,c):
    draw.rectangle(tuple(map(p,(x1,y1,x2,y2))),fill=c)

def text(draw,x,y,val,size=24,c=ink,anchor='lm',heavy=False):
    draw.text((p(x),p(y)),val,fill=c,font=font(size),anchor=anchor,stroke_width=1 if heavy else 0)

def stroke(draw,xy,c,w=1):
    draw.line(tuple(map(p,xy)),fill=c,width=max(1,p(w)),joint='curve')

def mark(draw,x,y,r,c,edge=None):
    draw.ellipse(tuple(map(p,(x-r,y-r,x+r,y+r))),fill=c,outline=edge,width=p(1.6))

@lru_cache(None)
def vehicle(name,scale):
    car=Image.open(BASE/'assets'/(name+'.png')).convert('RGBA')
    car=car.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return car.resize((p(4.6*scale),round(p(4.6*scale)*car.height/car.width)),Image.Resampling.LANCZOS)

def stabilize(track):
    # Coordinate origin and terminal positions are invariant. No smoothed
    # sample is ever used by scoring, planning, printed data or curves.
    x=np.pad(track,2,mode='edge')
    y=np.convolve(x,np.array([1,2,3,2,1])/9,'valid')
    return np.maximum.accumulate(np.clip(y,track[0],track[-1]))

def values(event):
    trace=pd.read_csv(BASE/'trajectories.csv')
    d=trace[(trace.event==event)&(trace['mode']=='pairf')].copy()
    m=pd.read_csv(BASE/'summary.csv')
    res=m[(m.event==event)&(m['mode']=='pairf')].iloc[0]
    a=pd.read_csv(BASE/'screen.csv')
    row=a[a.event==event].iloc[0]
    d['visfront']=stabilize(d.xf.to_numpy())
    d['visrear']=stabilize(d.xr.to_numpy())
    assert np.all(d.visfront-d.baseline_x>0)
    return d.reset_index(drop=True),res,row

class Film:
    def __init__(self,event):
        self.event=event
        d,self.stats,self.meta=values(event)
        self.d=d
        self.t=d.t.to_numpy()
        self.xmin=d.visrear.min()-9.2-1.1
        self.xmax=d.visfront.max()+4.6+1.1
        self.scale=1100/(self.xmax-self.xmin)
        self.x=lambda s:42+self.scale*(s-self.xmin)
        self.maxdist={8469:3,8657:5,8676:12}[event]
        self.background=self.canvas()
    def canvas(self):
        canvas=Image.new('RGB',(S*W,S*H),paper)
        d=ImageDraw.Draw(canvas)
        rect(d,0,0,W,93,ink)
        text(d,34,32,'100-Car   |   事故 %d'%self.event,32,'white',heavy=True)
        text(d,34,70,'自然驾驶研究  /  10 Hz 车载雷达与车速记录',19,'#c5d8e3')
        text(d,500,32,{8469:'信号灯前，前车起步后再次停车',8657:'前车在本车道内停车，自车继续接近',8676:'拥堵跟车，前车停止后自车仍在加速'}[self.event],28,'white')
        text(d,500,70,'同一前车与后车轨迹，仅改变自车纵向控制',20,'#c5d8e3')
        for j,y in enumerate((210,423)):
            rect(d,35,y-76,1149,y+74,'#394650')
            for z in (y-72,y+70):
                stroke(d,(35,z,1149,z),'#c2cbcc',2)
            for i in range(-20,26,3):
                x1=max(38,self.x(i))
                x2=min(1146,self.x(i+1.25))
                if x2>x1:
                    for z in (y+56,):stroke(d,(x1,z,x2,z),'#9baab1',2.6)
            text(d,37,y-96,['原始记录','自车干预'][j],27,[rust,teal][j],heavy=True)
            text(d,236,y-96,['驾驶员操作','PAIRF 纵向制动'][j],22,muted)
            for i,lab in enumerate(['前距','后距','车速']):
                text(d,1178,y-48+i*49,lab,22,muted)
            if j==0:stroke(d,(36,y+85,1404,y+85),line,.9)
        text(d,37,537,'前向距离随时间变化  /  m',24,ink,heavy=True)
        for x,c,label in [(470,rust,'原记录'),(661,teal,'自车干预')]:
            stroke(d,(x,537,x+44,537),c,3)
            mark(d,x+22,537,4,c)
            text(d,x+54,537,label,21,c)
        text(d,1396,537,'自车制动时序',24,ink,'rm',True)
        stroke(d,(927,518,927,761),line,1)
        text(d,41,806,'纵向位置重建  ·  邻车图标位置平滑，曲线与数值使用未平滑距离  ·  道路和车身为示意，非现场录像',19,muted)
        text(d,1396,806,'0 s 为事件标注起点',18,muted,'rm')
        stroke(d,(35,775,1405,775),line,1)
        return canvas
    def frame(self,t):
        im=self.background.copy()
        d=ImageDraw.Draw(im)
        def scalar(key):
            return float(np.interp(t,self.t,self.d[key]))
        index=np.searchsorted(self.t,t+1e-5,side='right')-1
        current=self.d.iloc[max(0,index)]
        text(d,1396,33,'%+.2f s'%t,34,'white','rm',True)
        text(d,1396,69,'同步帧  %d'%current.sync,18,'#c5d8e3','rm')
        xf,xr=scalar('visfront'),scalar('visrear')
        for j,y in enumerate((210,423)):
            x=scalar('x' if j else 'baseline_x')
            v=scalar('v' if j else 'baseline_v')
            gf=scalar('front_gap' if j else 'radar_front')
            gr=scalar('rear_gap' if j else 'radar_rear')
            color=[rust,teal][j]
            label='原驾驶状态' if not j else '等待触发'
            if j==1 and t<0:
                label='干预前记录'
            if j==0 and t>=self.t[-1]-.001:
                label='原事件标注为追尾  ·  近距回波'
            elif j==1:
                if t>=self.stats.active:label='制动中' if scalar('a')<-.1 else '制动释放'
                elif t>=self.stats.sent:label='指令已发出，等待执行'
            if j and v<.01 and t>self.stats.active:label='已停车'
            text(d,1145,y-97,label,21,color,'rm')
            for k,val in enumerate(['%.2f m'%gf,'%.2f m'%gr,'%.2f m/s'%v]):
                text(d,1394,y-48+49*k,val,28,color if k==0 else ink,'rm',k==0)
            for name,pos,txt in [('white',xr-6.9,'后车  %d'%self.meta.rear_id),
                                 ('gold',x-2.3,'自车 E'),('blue',xf+2.3,'前车  %d'%self.meta.front_id)]:
                car=vehicle(name,self.scale)
                px=self.x(pos)
                im.paste(car,(p(px)-car.width//2,p(y+1)-car.height//2),car)
                text(d,px,y-59,txt,20,'white','mm',True)
            x0,x1=self.x(x),self.x(xf)
            if x1-x0>4:
                stroke(d,(x0,y+17,x0,y+35,x1,y+35,x1,y+17),'#ffb197' if not j else '#8bffdb',2.1)
            else:
                stroke(d,(x0+1,y-31,x0+1,y+37),'#ff8266',3.2)
            if gf<.3 and not j:
                mark(d,x1,y+35,4.5,'#ff8059')
        xa,xb,ya,yb=88,883,720,570
        tx=lambda s:xa+(xb-xa)*(s-self.t[0])/(self.t[-1]-self.t[0])
        ty=lambda g:ya-(ya-yb)*g/self.maxdist
        for i in range(4):
            y=ty(i*self.maxdist/3)
            stroke(d,(xa,y,xb,y),line,.85)
            text(d,xa-12,y,'%g'%(round(i*self.maxdist/3,1)),17,muted,'rm')
        for i in range(-2,int(self.t[-1])+1):
            text(d,tx(i),yb+170,str(i),17,muted,'mm')
        text(d,xb,740,'s',19,muted,'rm')
        for tm in (self.stats.sent,self.stats.active):
            if tm<=t:
                for y in range(ya, yb,-10):
                    stroke(d,(tx(tm),y,tx(tm),y-4),'#7b8d92',1.3)
        for key,color in [('radar_front',rust),('front_gap',teal)]:
            pts=[]
            for sec,gap in zip(self.t,self.d[key]):
                if sec>=t:break
                pts.extend([tx(sec),ty(gap)])
            px,py=tx(t),ty(scalar(key))
            pts.extend([px,py])
            if len(pts)>2:stroke(d,pts,color,4.7 if key=='radar_front' else 2.4)
            mark(d,px,py,4.5,color,'white')
        sent,active=self.stats.sent,self.stats.active
        for j,(start,caption) in enumerate([(sent,'首次下发'),(active,'制动生效'),(self.stats.end,'回放终点')]):
            px,py=976,586+60*j
            if j!=2:stroke(d,(px,py,px,py+60),line,1.6)
            mark(d,px,py,7,teal if t>=start-.001 else paper,teal if t>=start-.001 else line)
            text(d,px+24,py,caption,23,ink if t>=start-.001 else muted)
            text(d,1392,py,('%.2f s'%start) if t>=start-.001 else '—',24,teal,'rm',True)
        return im.resize((W,H),Image.Resampling.LANCZOS)
    def write(self):
        path=BASE/('event%d'%self.event)
        a=self.frame(self.t[-1])
        a.save(path.with_suffix('.png'))
        fps=20
        times=np.linspace(self.t[0],self.t[-1],round((self.t[-1]-self.t[0])*fps)+1)
        cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-s',f'{W}x{H}',
             '-pix_fmt','rgb24','-framerate',str(fps),'-i','-','-an','-vcodec','libx264',
             '-threads','2','-crf','17','-preset','fast','-movflags','faststart','-pix_fmt','yuv420p',
             str(path.with_suffix('.mp4'))]
        p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        for t in times:
            p.stdin.write(self.frame(t).tobytes())
        for _ in range(fps*2):
            p.stdin.write(a.tobytes())
        p.stdin.close()
        assert p.wait()==0
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(path.with_suffix('.mp4')),
                        '-filter_complex_threads','2','-filter_complex',
                        'fps=10,scale=1080:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4',
                        '-loop','0',str(path.with_suffix('.gif'))],check=True)

if __name__=='__main__':
    for event in (map(int,sys.argv[1:]) if sys.argv[1:] else (8676,8657,8469)):
        Film(event).write()
