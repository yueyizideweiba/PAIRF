from PIL import Image,ImageFont,ImageDraw
from pathlib import Path
import os
media=Path('car/media');out=Path('paper/figures')
def label(x,y,s,size=46,col='#162636'):
 d.text((x,y),s,anchor='mm',font=ImageFont.truetype(str(Path.home()/'.fonts/simsun.ttc'),size),fill=col)
a=Image.open(media/'01.png')
b=Image.new('RGB',(2286,820),'white');d=ImageDraw.Draw(b)
for i,(name,score,result) in enumerate(zip(['仅制动','按前车排序，左移','多车排序，右移'],['0.392　 /　0.000','0.103　 /　1.000','0.108　 /　0.000'],['4.75 s　E 与 X 接触','2.95 s　E 与 Y 接触','4.75 s　E 从 X 右侧通过'])):
 x=i*768
 b.paste(a.crop((x,956+88,x+750,956+688)),(x,144))
 label(x+375,38,f'（{"abc"[i]}）{name}',52)
 label(x+375,108,'E–X / E–Y　'+score,43,'#204969')
 label(x+375,782,result,48,'#913022' if i!=2 else '#145244')
b.save(out/'directions.png')
b=Image.new('RGB',(2452,1576),'white');d=ImageDraw.Draw(b)
for i,st in enumerate(['02','03']):
 a=Image.open(media/(st+'.png'))
 for j in range(3):
  x=j*824;y=i*730
  b.paste(a.crop((x,128-i*98,x+804,758+i*32)),(x,y))
  label(x+402,y+670+130*i,([['（a）横穿　2.75 s','（b）取消复核　4.15 s','（c）本文方法　4.15 s'],['（d）汇入　2.25 s','（e）主冲突优先　3.85 s','（f）本文方法　3.85 s']])[i][j],48)
b.save(out/'responses.png')
for n in ('directions','responses'):
 a=Image.open(out/(n+'.png'));a.thumbnail((910,610));a.save(n+'.jpg',quality=91)
