"""Assemble matched, original CARLA cameras. Requires Pillow, OpenCV, NumPy, FFmpeg."""
from functools import lru_cache
import csv, gzip, json, math, os, subprocess
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE=Path(__file__).resolve().parent
FILES=HERE.parent/'comparison/camera/middle'
MODES=(('basiceq','BasicAgent'),('behavioreq','BehaviorAgent'),('full','PAIRF'))
WIDTH,HEIGHT=1920,1080
PANEL=(1080,288)
CROP_X,CROP_Y=20,450
INK='#202427'
SPEC='#53595e'
cv2.setNumThreads(1)
@lru_cache(None)
def face(n):
    return ImageFont.truetype(os.getenv('SONGTI','/usr/local/share/fonts/simsun.ttc'),n)
def text(g,x,y,t,n,c=INK,b=False,anchor='lm'):
    g.text((x,y),t,anchor=anchor,font=face(n),fill=c,stroke_width=int(b),stroke_fill=c)
def coord(camera,xyz):
    x,y,z=xyz[:3]
    scale=camera['width']*.5/math.tan(math.radians(camera['fov']*.5))/(camera['z']-z-.73)
    # A 90-degree clockwise rotation turns increasing road coordinates rightward.
    return round(camera['height']*.5-1+(x-camera['x'])*scale-CROP_X),round(camera['width']*.5+(y-camera['y'])*scale-CROP_Y)
def prepare():
    with (FILES.parent.parent/'demo_records.csv').open() as f:
        reference={r['mode']:r for r in csv.DictReader(f) if r['scene']=='middle'}
    data=[]
    for method,title in MODES:
        with gzip.open(FILES/(method+'.json.gz')) as f:
            d=json.load(f)
        steps=d['log']
        assert [i['step'] for i in steps]==list(range(136))
        assert all(i['frame']==steps[0]['frame']+i['step'] for i in steps)
        assert not d['collisions']
        if data:
            assert data[0][1]['log'][0]['xyz']==steps[0]['xyz']
            assert data[0][1]['spec']==d['spec']
            assert data[0][1]['camera']==d['camera']
        dist=steps[-1]['pos'][0]-steps[0]['pos'][0]
        assert abs(float(reference[method]['distance'])-dist)<.00051
        captures=[cv2.VideoCapture(str(FILES/(method+'_'+ext+'.mp4'))) for ext in ('bev','front')]
        for c in captures:assert c.get(cv2.CAP_PROP_FRAME_COUNT)==136 and c.get(cv2.CAP_PROP_FPS)==20
        data.append((title,d,captures))
        print(title,round(dist,3),round(steps[-1]['v'][0]*3.6,3))
    return data
def aerial(d,pic,k):
    pic=cv2.rotate(pic,cv2.ROTATE_90_CLOCKWISE)
    bg=pic[CROP_Y:CROP_Y+288,CROP_X:CROP_X+1080].copy()
    trail=np.array([coord(d['camera'],item['xyz'][0]) for item in d['log'][:k+1]],dtype=np.int32)
    x,y=trail[-1]
    assert 25<x<1055 and 25<y<263
    if k:
        cv2.polylines(bg,[trail],False,(76,47,10),7,cv2.LINE_AA)
        cv2.polylines(bg,[trail],False,(222,248,103),3,cv2.LINE_AA)
        for i in range(0,k,10):
            cv2.circle(bg,tuple(trail[i]),5,(73,48,12),-1,cv2.LINE_AA)
            cv2.circle(bg,tuple(trail[i]),3,(222,248,103),-1,cv2.LINE_AA)
        # Do not paint over the ego vehicle or surrounding cars.
        mask=np.zeros((288,1080),np.uint8)
        for xyz in d['log'][k]['xyz']:
            rect=(tuple(float(v) for v in coord(d['camera'],xyz)),(56.,26.),float(xyz[3]))
            cv2.fillConvexPoly(mask,np.int32(cv2.boxPoints(rect)),255)
        np.copyto(bg,pic[CROP_Y:CROP_Y+288,CROP_X:CROP_X+1080],where=mask[:,:,None].astype(bool))
    return Image.fromarray(cv2.cvtColor(bg,cv2.COLOR_BGR2RGB))
def frame(k,data):
    out=Image.new('RGB',(WIDTH,HEIGHT),'white');g=ImageDraw.Draw(out)
    text(g,26,34,'前车急刹与通行距离',33,INK,True)
    text(g,540,34,'CARLA Town05',28,INK)
    text(g,1894,34,'仿真时刻 %.2f s'%(k*.05),28,INK,False,'rm')
    g.line((26,66,1894,66),fill=INK,width=2)
    text(g,151,101,'自车控制器',26,INK,False,'mm')
    text(g,828,101,'固定俯视',26,INK,False,'mm')
    text(g,1638,101,'自车前视',26,INK,False,'mm')
    for row,(title,d,caps) in enumerate(data):
        y=137+row*301
        r=d['log'][k];progress=r['pos'][0]-d['log'][0]['pos'][0]
        for j,cap in enumerate(caps):
            ok,raw=cap.read();assert ok
            if j==0:out.paste(aerial(d,raw,k),(288,y))
            else:
                front=cv2.resize(raw,(512,288),interpolation=cv2.INTER_AREA)
                out.paste(Image.fromarray(cv2.cvtColor(front,cv2.COLOR_BGR2RGB)),(1382,y))
        text(g,151,y+48,'（%s）'%('abc'[row]),26,INK,False,'mm')
        text(g,151,y+90,title,31,INK,True,'mm')
        text(g,151,y+158,'车速  %5.1f km/h'%(r['v'][0]*3.6),25,INK,False,'mm')
        text(g,151,y+203,'位移  %5.2f m'%progress,25,INK,False,'mm')
        if row<2:g.line((26,y+294,270,y+294),fill='#aaaaaa',width=1)
    g.line((26,1029,1894,1029),fill=INK,width=1)
    for i,(color,t) in enumerate([('#f6af12','自车 E'),('#c03f32','前车 X'),('#216ac3','左后车 Y'),('#139773','右前车 A')]):
        x=26+i*177
        g.rectangle((x,1048,x+24,1062),fill=color)
        text(g,x+36,1055,t,24,INK)
    g.line((772,1055,844,1055),fill='#0a2f4c',width=7)
    g.line((772,1055,844,1055),fill='#67f8de',width=3)
    for x in (773,808,843):g.ellipse((x-5,1050,x+5,1060),fill='#67f8de',outline='#0a2f4c',width=2)
    text(g,865,1055,'自车已驶轨迹（每 0.5 s 一点）',24,INK)
    text(g,1894,1055,'位移按自车沿道路参考线的前进距离计算。',24,SPEC,False,'rm')
    return out
if __name__=='__main__':
    data=prepare()
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-video_size',f'{WIDTH}x{HEIGHT}','-r','10','-i','pipe:0','-an','-c:v','libx264','-threads','4','-pix_fmt','yuv420p','-crf','16','-movflags','+faststart',str(HERE/'peers.mp4')],stdin=subprocess.PIPE)
    for k in range(136):
        im=frame(k,data)
        if k==117:im.save(HERE/'peers.jpg',quality=95,subsampling=0)
        proc.stdin.write(im.tobytes())
    proc.stdin.close();assert proc.wait()==0
    for _,_,caps in data:
        for cap in caps:
            assert not cap.read()[0]
            cap.release()
    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(HERE/'peers.mp4'),'-filter_complex_threads','1','-filter_complex','fps=6.25,scale=1152:648:flags=lanczos,split[base][other];[base]palettegen=max_colors=255:stats_mode=full[pal];[other][pal]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle','-loop','0',str(HERE/'peers.gif')],check=True)
