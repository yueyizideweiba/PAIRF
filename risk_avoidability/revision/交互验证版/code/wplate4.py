from plates3 import *
from clear4 import episode
import gzip,os,json
from pathlib import Path
def render():
 base=Path(os.environ['U'])
 j=59
 sets=[episode(j,q,base/'trace') for q in ['field','joint']]
 a,k,m0,cmd=sets[0]
 b,_,m1,cmd1=sets[1]
 raw=json.load(gzip.open(base/'raw'/f'{j:03d}.json.gz'))
 org=lambda z:np.array([z['x'],z['y']])
 shift=org(raw['objects'][k]['position'][0])-a[0,k,:2]
 assert np.allclose(a[0,k,:],b[0,k,:])
 assert cmd[11,1]!=cmd[11,2]
 for l,obj in enumerate(raw['objects']):
  if obj['valid'][0] and a[0,l,0]>-9000:assert np.linalg.norm(org(obj['position'][0])-shift-a[0,l,:2])<.01
 f,axes=layout(1,3,2.0,.27,.23,gap=.026)
 for h,ax in enumerate(axes[0]):
  header(ax,['(a) 首次改选，1.1 s','(b) 不计逐车新增，3.2 s','(c) 加入逐车新增，3.2 s'][h])
  trace,k,g,cmd=sets[int(h==2)];u=32 if h else 11
  trace=trace.copy();mat=np.array([[0,-1],[1,0]])
  trace[...,:2]=trace[...,:2]@mat;trace[...,2:4]=trace[...,2:4]@mat;trace[...,4]-=np.pi/2
  st=trace[u]
  x,y=([-1.7,-9.5] if not h else [9.7,-11.6])
  hw=14.2 if not h else 10.5
  w=ax.get_position();hy=hw*w.height*f.get_figheight()/(w.width*width)
  ax.set(xlim=(x-hw,x+hw),ylim=(y-hy,y+hy),aspect='equal',xticks=[],yticks=[])
  ax.set_facecolor('#475865')
  for sp in ax.spines.values():sp.set_visible(False)
  for r in raw['roads']:
   kind=r['type']
   if not kind in ('lane','road_line','road_edge'):continue
   pts=(np.array([org(v) for v in r['geometry']])-shift)@mat
   if len(pts)<2:continue
   style={'lane':('#79909d',.54,':'),'road_line':('#e9eaea',.71,'--'),'road_edge':('#e7c895',1.3,'-')}[kind]
   ax.plot(*pts.T,color=style[0],lw=style[1],ls=style[2],zorder=2)
  for l in [0,k]:
   color=ego if l==k else cyan
   if h:track(ax,trace[:u+1,l,:2],color,'-' if l==k else '--',1.1)
   else:
    loc=st[l,:2];v=st[l,2:4]
    ax.annotate('',xy=loc+.96*v,xytext=loc+.28*v,arrowprops=dict(color=color,lw=1.1,arrowstyle='-|>'))
  for l,v in enumerate(st):
   if abs(v[0]-x)>hw or abs(v[1]-y)>hy or v[10] or v[9]!=1:continue
   off={0:(14,15),k:(-15,-19) if h else (-12,-20),41:(21,4)}.get(l,(-17,-8))
   entity(ax,S(cls='car',dimensions=[v[6],1.5,v[5]]),v[:2],np.pi/2-v[4],ego if l==k else (plum if l==0 else aux),('自车' if l==k else '')+str(int(v[8])),off,white)
  note(ax,.96,.116,'投影间隙 %.2f m'%g[u,0] if h else '目标速度改选',align='right')
  scale(ax,hw,3)
 keylines(f,[('自车 709',ego,'-'),('邻车 567',cyan,'--'),('车道分界',white,'--')],y=.12)
 save(f,'public4')
if __name__=='__main__':render()
