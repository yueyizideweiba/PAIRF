"""Figure 10. CARLA contact frames and the body histories leading up to them."""
from pathlib import Path
import gzip
import json
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CAM = ROOT / 'carla/camera/middle'
sys.path.insert(0,str(ROOT/'carla'))
from visualize import project, transform, PROFILES, NAMES

INK = '#151719'
W, H, SPACE = 782, 744, 24
ZOOM = 2.12
TRACES = ['#c67900', '#ad2924', '#1656a1', '#008571']


def label(draw, position, message, size=44, halo=0):
    f = ImageFont.truetype(os.environ.get('SONGTI','/usr/local/share/fonts/simsun.ttc'),size,index=0)
    draw.text(tuple(position),message,font=f,anchor='mm',fill=INK,stroke_width=halo,stroke_fill='white')


def line(draw, pts, color, width, edge=1):
    pts = [tuple(np.rint(p).astype(int)) for p in pts]
    draw.line(pts,fill='white',width=width+2*edge,joint='curve')
    draw.line(pts,fill=color,width=width,joint='curve')


def marker(draw, location, offset, idx):
    target = location+offset
    unit = offset/np.linalg.norm(offset)
    start = location + unit * min(28/max(abs(unit[0]),.01), 61/max(abs(unit[1]),.01))
    end = target - unit * (68 if idx==0 else 19)
    line(draw,[start,end],INK,3)
    label(draw,target,'自车 E' if idx==0 else NAMES[idx],44 if idx==0 else 48,halo=4)


def path(draw, locations, t, idx):
    # Keep the history from the first decision at 1.50 s. Do not paint over vehicle roofs.
    history = locations[30:t+1,idx]
    visible = np.ones(len(history),bool)
    for x,y in locations[t]:
        visible &= (np.abs(history[:,0]-x)>27) | (np.abs(history[:,1]-y)>59)
    ids = np.flatnonzero(visible)
    for group in np.split(ids, np.flatnonzero(np.diff(ids)>1)+1):
        if len(group)>1:
            line(draw,history[group],TRACES[idx],7 if idx==0 else 5,1)


def scale_bar(draw,camera):
    f = camera['width']/2/math.tan(math.radians(camera['fov']/2))
    length = 5*ZOOM*f/(camera['z']-.87)
    x, y = W-42-length, H-33
    line(draw, [(x,y-12),(x,y),(x+length,y),(x+length,y-12)],INK,4,2)
    label(draw,(x+length/2,y-39),'5 m',38,halo=3)


out = Image.new('RGB',(2394,891),'white')
g = ImageDraw.Draw(out)
items = [
    (90,(593,363),'(a) 车道内制动','E–X 追尾',
        [(0,(166,18)),(1,(-122,0)),(3,(110,29)),(2,(-108,15))]),
    (61,(593,513),'(b) 短时侧向检查','左移后 E–Y 侧碰',
        [(0,(-146,-13)),(1,(0,-113)),(2,(-106,12)),(3,(103,-9))]),
    (75,(593,440),'(c) 多车风险重选','右移并制动，全程无接触',
        [(0,(147,16)),(1,(0,-114)),(2,(-105,-5)),(3,(109,-5))])]
initial = None
for i,(t,center,head,foot,tags) in enumerate(items):
    stem = PROFILES[i]
    with gzip.open(CAM/(stem+'.json.gz')) as f:
        z = json.load(f)
    if initial is None:
        initial = z['log'][0]['xyz']
    np.testing.assert_array_equal(z['log'][0]['xyz'],initial)
    events = sorted((f-z['log'][0]['frame'],''.join(sorted((a,b)))) for f,a,b,_ in z['collisions'])
    assert (events[0] if events else None) == [(90,'EX'),(61,'EY'),None][i]
    print(stem,t/20,events[:1])
    video = cv2.VideoCapture(str(CAM/(stem+'.mp4')))
    assert video.get(cv2.CAP_PROP_FPS)==20
    video.set(cv2.CAP_PROP_POS_FRAMES,t)
    ok,img = video.read()
    video.release()
    assert ok
    pic,p = transform(img,project(z),center,ZOOM,W,H)
    q = ImageDraw.Draw(pic)
    for idx in (3,2,1,0):
        path(q,p,t,idx)
    for idx,delta in tags:
        marker(q,p[t,idx],delta,idx)
    scale_bar(q,z['camera'])
    q.rectangle((0,0,W-1,H-1),outline='#4b4c4d',width=2)
    x = (W+SPACE)*i
    out.paste(pic,(x,0))
    label(g,(x+W/2,785),head+'  %.2f s'%(t/20),45)
    label(g,(x+W/2,853),foot,42)
out.save(ROOT/'figures/junction.png',dpi=(350,350))
