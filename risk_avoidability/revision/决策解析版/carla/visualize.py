"""Overhead CARLA RGB images with past paths projected at measured vehicle heights."""
from pathlib import Path
from functools import lru_cache
import math,gzip,json,sys,os,csv,subprocess
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
cv2.setNumThreads(1)
ROOT=Path('camera')
PROFILES=('brake','one','full')
NAMES='EXYABC'
COLORS=['#935206','#B12A22','#054D95','#00615C','#35495D','#3D476D']
PATHS=['#FFD055','#E75547','#3C99F4','#40CBC0','#F2F4F8','#8A94BE']
DARK='#132E45'
@lru_cache(None)
def font(size):
    return ImageFont.truetype(os.environ.get('SONG_FONT','/usr/local/share/fonts/simsun.ttc'),size,index=0)
def label(draw,position,txt,size,color=DARK,anchor='mm',weight=0):
    draw.text(tuple(position),txt,font=font(size),fill=color,anchor=anchor,stroke_fill=color,stroke_width=weight)
def point(z):
    return tuple(np.rint(z).astype(int))
def load(name,m):
    root=ROOT/name
    log=json.load(gzip.open(root/(m+'.json.gz')))
    return log,cv2.VideoCapture(str(root/(m+'.mp4')))
def project(z):
    raw=np.array([t['xyz'] for t in z['log']])
    cam=z['camera'];x,y,h=raw[...,0],raw[...,1],raw[...,2]+.87
    ratio=cam['width']/2/math.tan(math.radians(cam['fov'])/2)
    u=cam['width']/2+(y-cam['y'])*ratio/(cam['z']-h)
    v=cam['height']/2-(x-cam['x'])*ratio/(cam['z']-h)
    return np.stack([u,v],-1)
def transform(img,coords,center,zoom,w,h):
    matrix=np.c_[zoom*np.eye(2),[w/2,h/2]-zoom*np.asarray(center)]
    assert min(center[0]-w/2/zoom,center[1]-h/2/zoom)>-1
    assert max(center[0]+w/2/zoom,center[1]+h/2/zoom)<1137
    crop=cv2.warpAffine(img,matrix,(w,h),flags=cv2.INTER_CUBIC)
    loc=(coords-np.array(center))*zoom+[w/2,h/2]
    return Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)),loc
def trace(draw,p,t,who,scale=1):
    # Traces terminate behind the roof to keep the vehicle visible.
    for i in reversed(who):
        path=p[:t+1,i]
        travel=np.linalg.norm(np.diff(path,axis=0),axis=1)
        dist=np.r_[0,np.cumsum(travel[::-1])][::-1]
        visible=(dist>29*scale)&(dist<215*scale)
        # Clip trails at every currently visible vehicle, preserving its roof.
        for idx in range(len(p[t])):
            if i==idx:continue
            u,v=p[t,idx]
            visible&=((abs(path[:,0]-u)>19*scale)|(abs(path[:,1]-v)>31*scale))
        points=np.where(visible)[0]
        for indices in np.split(points,np.where(np.diff(points)>1)[0]+1):
            if len(indices)<2:continue
            line=[point(pt) for pt in path[indices]]
            draw.line(line,fill=COLORS[i],width=max(3,round(4*scale)),joint='curve')
            draw.line(line,fill=PATHS[i],width=max(1,round(2.5*scale)),joint='curve')
def marker(draw,car,tagpos,idx,size=36,ego=True):
    text=('自车 E' if ego else 'E') if not idx else NAMES[idx]
    x,y=point(tagpos);dx,dy=tagpos-car
    length=math.hypot(dx,dy)
    if length>size:draw.line([point(car+(tagpos-car)*(.53*size/length)),(x,y)],fill=COLORS[idx],width=max(2,size//12))
    w=(len(text)/2-.07)*size if len(text)>1 else size*.61
    r=size*.61
    draw.rounded_rectangle((round(x-w),round(y-r),round(x+w),round(y+r)),radius=round(size*.14),fill=COLORS[idx],outline='white',width=2)
    label(draw,(x,y),text,size,'white',weight=1)
