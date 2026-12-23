"""Figure 9. Synchronous observation and three forecasts from the same CARLA state."""
from pathlib import Path
import gzip
import json
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

from viewer import frames, source, font, rgb
from planner import separation

ROOT = Path(__file__).resolve().parents[1]
CAM = ROOT / 'comparison/camera/middle'
STEP = 30
NAMES = 'EXYABC'
INK, EGO, OTHER = '#151719', '#006045', '#164f99'
# Common overhead window: the pixel coordinates are directly comparable across columns.
W, H = 702, 997
SPACE = 24
LEFT, TOP = 397, 325
PX = W / 402
with gzip.open(CAM / 'full.json.gz') as handle:
    log = json.load(handle)
state = list(frames('middle'))[STEP//5]
camera = log['camera']
np.testing.assert_allclose(log['log'][STEP]['xyz'], source('middle')['log'][STEP]['xyz'], atol=1e-6)
assert int(state['step']) == STEP and int(state['k']) == 16
assert camera['width'] == camera['height'] == 1136
assert log['front']['fov'] == 90
focal = camera['width']/2 / math.tan(math.radians(camera['fov']/2))
scale = focal / (camera['z']-.72) * PX


def read(view):
    video = cv2.VideoCapture(str(CAM / ('full_'+view+'.mp4')))
    assert video.get(cv2.CAP_PROP_FPS) == 20
    video.set(cv2.CAP_PROP_POS_FRAMES, STEP)
    ok, a = video.read()
    video.release()
    assert ok
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def position(v):
    return np.array([(568-LEFT)*PX + (v[1]-camera['y'])*scale,
                     (568-TOP)*PX - (v[0]-camera['x'])*scale])


def text(draw, xy, name, size=51, color=INK, halo=0):
    draw.text(tuple(xy), name, font=font(size), fill=color, anchor='mm',
              stroke_width=halo, stroke_fill='white')


def line(draw, pts, color, width, edge=1):
    pts = [tuple(np.rint(p).astype(int)) for p in pts]
    draw.line(pts, fill='white', width=width+2*edge, joint='curve')
    draw.line(pts, fill=color, width=width, joint='curve')


def dot(draw, xy, color, ego):
    x, y = xy
    bounds = (x-8, y-8, x+8, y+8)
    shape = draw.ellipse if ego else draw.rectangle
    shape(bounds, fill=color, outline='white', width=2)


def scale_bar(draw):
    x, y = W-45-5*scale, H-34
    line(draw, [(x,y-12), (x,y), (x+5*scale,y), (x+5*scale,y-12)], INK, 4, 2)
    text(draw, (x+2.5*scale, y-41), '5 m', 43, halo=3)


def border(draw, box):
    draw.rectangle(box, outline='#4b4c4d', width=2)


def observation():
    image = overhead.copy()
    g = ImageDraw.Draw(image)
    # The lower crop occupies exactly the same roadway coordinates as the other panels.
    for idx, dx in enumerate([-86, -88, -88, 88]):
        x, y = position(state['xy'][idx])
        sign = np.sign(dx)
        line(g, [(x+28*sign,y), (x+dx-21*sign,y)], INK, 3)
        text(g, (x+dx,y), NAMES[idx], 54, halo=4)
    scale_bar(g)
    y0 = 371
    border(g, (0,y0,W-1,H-1))
    g.rectangle((0,0,W-1,y0-1), fill='white')
    sh = y0 - 16
    a = read('front')
    # Project the labels using the front-camera matrix from the same frame.
    x0, v0 = 105, 60
    zoom = W/(a.shape[1] - 2*x0)
    matrix = np.c_[zoom*np.eye(2), -zoom*np.array([x0,v0])]
    pic = Image.fromarray(cv2.warpAffine(a, matrix, (W,sh), flags=cv2.INTER_AREA))
    q = ImageDraw.Draw(pic)
    T = np.array(log['front']['world_to_camera'][STEP])
    for i in [1,3]:
        x, y = state['xy'][i,:2]
        depth, right, height, _ = T @ [x, y, 1.52, 1]
        assert depth > 0
        u, v = (np.array([640+640*right/depth,360-640*height/depth])-[x0,v0])*zoom
        line(q, [(u,v-18),(u,v-58)], INK, 3)
        text(q, (u,v-84), NAMES[i], 54, halo=4)
    border(q, (0,0,W-1,sh-1))
    image.paste(pic,(0,0))
    return image


def candidate(k, j, i):
    image = overhead.copy()
    g = ImageDraw.Draw(image)
    e = state['ego'][:i+1,k]
    o = state['other'][j,1,:i+1,k]
    gaps = separation(e,o)
    gap = float(gaps[-1])
    assert (gaps[:-1] > 0).all() and (gap <= 0) == (k != 16)
    # One branch of one candidate, with centre samples every 0.3 seconds.
    for who, tr, color in [(j+1,o,OTHER), (0,e,EGO)]:
        pts = [position(state['xy'][who])] + [position(q) for q in tr]
        line(g, pts, color, 7, 2)
        for pt in pts[3::3]:
            dot(g, pt, color, who == 0)
        x, y, yaw = tr[-1]
        rotation = np.array([[math.cos(yaw),math.sin(yaw)],[-math.sin(yaw),math.cos(yaw)]])
        local = np.array([[2.39589,1.082],[2.39589,-1.082],[-2.39589,-1.082],[-2.39589,1.082]])
        poly = [tuple(position(v)) for v in local@rotation+[x,y]]
        ov = Image.new('RGBA',image.size)
        ImageDraw.Draw(ov).polygon(poly, fill=rgb(color)+(50,), outline=color, width=5)
        image.paste(ov,(0,0),ov)
        u, v = pts[-1]
        side = 1 if who and j!=1 else -1
        line(g, [(u+29*side,v),(u+74*side,v)], color, 3)
        text(g, (u+96*side,v), NAMES[who], 54, color, 4)
    scale_bar(g)
    border(g,(0,0,W-1,H-1))
    return image,gap


M = np.c_[PX*np.eye(2), -PX*np.array([LEFT,TOP])]
overhead = Image.fromarray(cv2.warpAffine(read('bev'), M, (W,H), flags=cv2.INTER_CUBIC))
out = Image.new('RGB',(2880,1160),'white')
g = ImageDraw.Draw(out)
out.paste(observation(),(0,0))
text(g,(W//2,1040),'(a) 同步观测  1.50 s',53)
for x, msg, color, ego in [(36,'自车 E',EGO,True),(380,'邻车',OTHER,False)]:
    line(g,[(x,1119),(x+98,1119)],color,7)
    for u in [x+26,x+72]:
        dot(g,(u,1119),color,ego)
    text(g,(x+201,1119),msg,48)
items = [(8,1,12,'(b) 左移并制动'), (14,2,18,'(c) 仅右移'), (16,2,18,'(d) 右移并制动')]
for col, (k,j,i,title) in enumerate(items,1):
    x = col*(W+SPACE)
    pic, gap = candidate(k,j,i)
    out.paste(pic,(x,0))
    text(g,(x+W//2,1040), title+'  +%.1f s'%state['ts'][i],53)
    result = '相交' if gap<=0 else '分离'
    value = ('-' if gap<0 else '')+'%.2f m'%abs(gap)
    text(g,(x+W//2,1119), f'E–{NAMES[j+1]} {result}  {value}',48)
    print(k,j,i,'projection gap',gap)
out.save(ROOT/'figures/sequence.png', dpi=(350,350))
