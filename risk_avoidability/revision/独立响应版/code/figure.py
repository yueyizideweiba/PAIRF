from pathlib import Path
import json,gzip,cv2,os
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
font=Path(os.environ.get('SIMSun',Path.home()/'.fonts/simsun.ttc'))
fm.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'pdf.fonttype':42,'font.size':8.3,'axes.unicode_minus':False,'svg.fonttype':'path','text.color':'#102b40'})
os.chdir(Path(__file__).resolve().parent.parent)
p=Path('carla/example/left1')
if not p.is_dir():p=Path(os.environ['D'])/p
fig=plt.figure(figsize=(6.87,1.98),layout=None)
for i,(name,t,cap,stat) in enumerate([('101full',160,'（a）两车接近','8.00 s'),('101full',225,'（b）仅即时制动','11.25 s'),('111full',225,'（c）增加延迟候选','11.25 s')]):
 q=json.load(gzip.open(p/(name+'.json.gz')))
 c=q['camera'];rec=q['log'][t];v=np.array(rec['xyz'])
 cx=c['width']/2;cy=c['height']/2
 f=cx/np.tan(np.deg2rad(c['fov']/2))
 pts=np.stack([cx+(v[:,1]-c['y'])*f/(c['z']-v[:,2]-.84),cy-(v[:,0]-c['x'])*f/(c['z']-v[:,2]-.84)],-1)
 stream=cv2.VideoCapture(str(p/(name+'.mp4')));stream.set(1,t)
 ok,pic=stream.read();assert ok;stream.release()
 ax=fig.add_axes([i/3+.002,.147,.329,.729])
 ax.imshow(pic[...,::-1]);ax.set_xlim(494,748);ax.set_ylim(385,223);ax.axis('off')
 for car,kn,col,off in [(0,'E','#915100',(0,-34)),(4,'B','#462653',(-20,-24)),(5,'C','#155873',(-28,12)),(1,'R','#126492',(7,-28))]:
    x,y=pts[car]
    if not(502<x<740 and 237<y<385): continue
    x1=np.clip(x+off[0],501,738);y1=np.clip(y+off[1],235,372)
    ax.annotate(kn,(x,y),xytext=(x1,y1),ha='center',va='center',color='white',bbox=dict(boxstyle='round,pad=.16',fc=col,ec='none'),arrowprops=dict(arrowstyle='-',lw=.9,color=col,shrinkA=0,shrinkB=6))
 print(i,pts[[0,4,5]],rec['v'][4],rec['v'][5])
 fig.text(i/3+.006,.936,cap,ha='left',va='center')
 fig.text((i+1)/3-.008,.936,stat,ha='right',va='center',color='#425761')
 fig.text(i/3+1/6,.068, ('B %.1f、C %.1f m/s'%tuple(np.array(rec['v'])[[4,5]])) if i==0 else ('B、C 接触' if i==1 else 'B、C 间距 1.01 m'),ha='center',va='center',color=['#263f50','#9f3926','#006860'][i])
for ext in ('png','svg','pdf'):fig.savefig('figures/fig10.'+ext,dpi=420,pad_inches=0)
