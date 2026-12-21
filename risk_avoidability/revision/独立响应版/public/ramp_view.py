"""Draw first-frame topology montages for visual auditing, without any simulation labels."""
from pathlib import Path
import numpy as np,orjson,gzip,os
from PIL import Image,ImageDraw,ImageFont
import pandas as pd
B=Path(__file__).parent
font=ImageFont.truetype(os.getenv('SONG','/usr/local/share/fonts/simsun.ttc'),18)
titles={'loop':'闭合环线','merge':'汇合车道','left':'左转通道','cross':'横穿','chain':'跟驰链'}
d=pd.read_csv(B/'waymo_pool.csv')
r=pd.read_csv(B/'ramp_pool.csv')
d=d[d.j.isin(r[(r.freeway>0)].j)]
d['kind']='ramp'
titles['ramp']='高速车道'
for kind in ['ramp']:
 rows=d.query('kind==@kind')
 w,h=328,340
 im=Image.new('RGB',(w*4,h*((len(rows)+3)//4)),(255,255,255))
 for idx,q in enumerate(rows.itertuples()):
    a=orjson.loads(gzip.decompress(Path(f'raw/{q.j}.json.gz').read_bytes()))
    m=Image.new("RGB",(w-3,h-4),(239,243,244));p=ImageDraw.Draw(m)
    o=a['objects'][q.ego];xy=np.array([q.x,q.y])
    def proj(x,y):
      return (w*.5+1.4*(x-q.x),h*.53-1.4*(y-q.y))
    for r in sorted(a['roads'],key=lambda v:v['type']=='road_edge'):
        t=r['type'];pts=[proj(x['x'],x['y']) for x in r['geometry']]; 
        if len(pts)>1 and t in ('lane','road_edge'):
            p.line(pts,fill=(79,99,107) if t=='road_edge' else (189,200,207),width=2 if t=='road_edge' else 1)
    for i,r in enumerate(a['objects']):
        if not r['valid'][0] or r['type']!='vehicle':continue
        pos=r['position'][0];x,y=proj(pos['x'],pos['y']);v=r['velocity'][0];a0=r['heading'][0]
        fill='#c44218' if i==q.ego else ('#006d88' if np.hypot(v['x'],v['y'])>.8 else '#798a92')
        u=1.4*.5*r['length'];b=1.4*.5*r['width']
        p.polygon([(x+dx*np.cos(a0)-dy*np.sin(a0),y-dx*np.sin(a0)-dy*np.cos(a0)) for dx,dy in [(-u,-b),(u,-b),(u,b),(-u,b)]],fill=fill)
        if np.hypot(v['x'],v['y'])>.8:p.line([(x,y),(x+v['x']*4.3,y-v['y']*4.3)],fill=fill,width=2)
    x,y=proj(*xy);p.ellipse((x-11,y-11,x+11,y+11),outline='#c44218',width=2)
    p.rectangle((0,0,w,27),fill='#dfe7eb');p.text((6,3),f"{q.j}   {titles[kind]}  "+('nuPlan' if q.j>12000 else 'Waymo'),fill='#1a3b4d',font=font)
    im.paste(m,((idx%4)*w,(idx//4)*h))
 im.save(B/f'view_{kind}.png')
