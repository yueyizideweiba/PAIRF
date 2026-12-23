"""Validate video inputs and compute turn timing across paired policies."""
from pathlib import Path
import numpy as np
import json,gzip,csv
import cv2,subprocess
from PIL import Image
def read(p):return json.load(gzip.open(p))
def states(z):return np.array([s['xyz'] for s in z['log']])
def hits(z):
    return sorted(set((e[0]-z['log'][0]['frame'],*sorted(e[1:3])) for e in z['collisions']))
def save(name,rows):
    with open(name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows=[]
for f in sorted(Path('camera').glob('*/*.json.gz')):
    a=read(f);seq=states(a);h=hits(a)
    name=f.parent.name;mode=a['mode']
    row=dict(scene=name,mode=mode,frames=len(seq))
    for stage in ('show','examples'):
        b=read(Path(stage)/name/f.name)
        e=np.max(abs(states(b)-seq))
        row[stage]=e
        assert e==0 and hits(b)==h,(f,e,hits(b)[:1],h[:1])
    video=cv2.VideoCapture(str(f.parent/(mode+'.mp4')))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT)==136 and video.get(cv2.CAP_PROP_FPS)==20
    video.release()
    rows.append(row)
save('video_verification.csv',rows)
print('verified',len(rows))
for name in ('crossing','merge','left','middle'):
    v=cv2.VideoCapture(name+'.mp4')
    assert v.get(cv2.CAP_PROP_FRAME_COUNT)==136 and v.get(cv2.CAP_PROP_FPS)==10
    v.release()
    assert Image.open(name+'.gif').n_frames==136
    print(name,'ok')
