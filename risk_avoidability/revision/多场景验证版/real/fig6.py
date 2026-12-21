"""exiD 78, 434 vs 432, counterfactual manoeuvres from frame 12025."""
import os
from pathlib import Path
import numpy as np,pandas as pd
from types import SimpleNamespace as NS
import maneuver as m

from art import plt,Polygon,width,ink,ego,target,aux,car,BG,pe
white='#fafbfd'
halo=[pe.withStroke(linewidth=1.9,foreground='#132330')]
def axes(f,x,y,w,h):
    return f.add_axes([x,y,w,h])
def title(f,x,y,text):
    f.text(x,y,text,ha='center',va='center',fontsize=8.95)
def line(a,p,c,ls='-',w=1.25,z=5):
    a.plot(*p.T,c=c,ls=ls,lw=w,zorder=z,solid_capstyle='round',
           path_effects=[pe.withStroke(linewidth=w+.85,foreground='#152536',alpha=.95)])
def label(a,pos,text,off,c=white):
    a.annotate(text,pos,xytext=off,textcoords='offset points',va='center',ha='center',fontsize=8.12,color=c,
               path_effects=halo,zorder=35,annotation_clip=True,
               arrowprops=dict(arrowstyle='-',color=c,lw=.6,shrinkA=1.5,shrinkB=4,
                               path_effects=[pe.withStroke(linewidth=1.42,foreground=ink)]))
def bar(a,n,x0=.05,y0=.076):
    x,y=a.get_xlim()
    a.plot([x0,x0+n/(y-x)],[y0]*2,lw=1.46,color=white,transform=a.transAxes,zorder=18,
           path_effects=[pe.withStroke(linewidth=2.8,foreground=ink)])
    a.text(x0+.017+n/(y-x),y0,str(n)+' m',va='center',color=white,fontsize=7.9,
           transform=a.transAxes,zorder=20,path_effects=halo)
def geometry(a,ctr,h):
    pos=a.get_position();w=h*(pos.width*width)/(pos.height*a.figure.get_figheight())
    x,y=ctr
    a.set(xlim=(x-w,x+w),ylim=(y-h,y+h),aspect='equal',xticks=[],yticks=[])
    a.set_autoscale_on(False)
    a.spines[:].set_visible(False)
def outline(p,heading,L,w):
    f=np.array([np.cos(heading),np.sin(heading)])
    n=np.array([-f[1],f[0]])
    return p+np.outer([1,1,-1,-1,1],f)*L/2+np.outer([1,-1,-1,1,1],n)*w/2
def gap18(u,v):
    y=np.array([[np.cos(q[4]),np.sin(q[4])] for q in (u,v)])
    x=np.column_stack([-y[:,1],y[:,0]])
    r=np.vstack([y,x])
    span=(np.abs(r@y.T)@np.array([u[5],v[5]])+np.abs(r@x.T)@np.array([u[6],v[6]]))/2
    return (np.abs(r@(u[:2]-v[:2]))-span).max()

import shapely as sh
out=Path(os.environ.get('Z',Path(__file__).resolve().parent))
s=Path('revision/动作配对版/study')
root=Path('highD_inD_exiD_rounD/exiD-dataset/data')
raw=pd.read_csv(root/'78_tracks.csv',usecols=range(11))
meta=pd.read_csv(root/'78_recordingMeta.csv').iloc[0]
bg,ext=BG.load('exiD',78,str(root))
assert meta.frameRate==25 and np.isclose(ext[1]/bg.shape[1],meta.orthoPxToMeter*6)
q=pd.read_csv(Path(__file__).with_name('decision6.csv')).query('ds=="exiD" and r==78 and f==12025 and e==434')
assert q[['base','chosen','state']].values.tolist()==[[19,19,2]]
a=pd.read_csv(s/'actions3.csv.gz').query('ds=="exiD" and r==78 and f==12025 and e==434').set_index('action')
a['F']=(a.w+a.wp)*.5
a['H']=(a.h+a.hp)*.5
assert np.array_equal(a.index.values,np.arange(20))
# Only one road-feasible candidate meets the 0.05 budget. This rules out H attribution.
assert a.index[a.road&(a.F<=.05)].tolist()==[19]
assert not m.comfort[19]
z={i:raw[(raw.trackId==i)&raw.frame.between(12025,12100)].sort_values('frame') for i in [432,434]}
assert all(np.array_equal(q.frame,np.arange(12025,12101)) for q in z.values())
p={i:q[['xCenter','yCenter']].values for i,q in z.items()}
h={i:np.deg2rad(q.heading.values) for i,q in z.items()}
dims={i:(q.length.iloc[0],q.width.iloc[0]) for i,q in z.items()}
v=z[434][['xVelocity','yVelocity']].values[0]
obj=NS(velocity=v,position=p[434][0],yaw=np.pi/2-h[434][0])
ids=[3,11,19]
np.testing.assert_allclose(m.B[ids],[6]*3);np.testing.assert_allclose(m.L[ids],[0,-1.8,-3.5])
xy,yaw=[q[0][:,ids] for q in m.poses([obj])[:2]]
heading=np.pi/2-yaw
def gap(xy,hd):
 return np.array([gap18(np.r_[p1,0,0,q,dims[434]],np.r_[p[432][n],0,0,h[432][n],dims[432]]) for n,(p1,q) in enumerate(zip(xy,hd),1)])
g=np.array([[gap(x,y) for x,y in zip(X,Y)] for X,Y in zip(xy,heading)])
np.testing.assert_allclose(g.min((0,2)),a.loc[ids,'margin'].values,atol=1e-4)
print(a.loc[ids,['F','H','margin','hit']])
print('measured min gap=',gap(p[434][1:],h[434][1:]).min())
for j in [0,1]:
 print(j, 'times at first contact or minimum',[(np.flatnonzero(q<=0)[0]+1 if min(q)<=0 else np.argmin(q)+1)*.04 for q in g[j]])
 print('min',g[j].min(-1))
for k in [55,59,64,69,74]:
 print('time=',(k+1)*.04,'xy',xy[1,:,k],p[432][k+1],'gap',g[1,:,k])
if __name__=="__main__":
 fig=plt.figure(figsize=(width,2.40))
 for i,desc in enumerate(['（a）仅制动','（b）制动与小幅转向','（c）制动与大幅转向']):
  x0=i*.337; w=.326
  color='#b34929' if i<2 else '#006355'
  normal=np.array([-v[1],v[0]])/np.linalg.norm(v)
  shift6=abs((xy[1,i,-1]-p[434][0]) @ normal)
  print('terminal lateral shift',i,shift6)
  title(fig,x0+w*.5,.944,desc+f'　横移 {shift6:.2f} m')
  pos=xy[1,i,-1];ang=heading[1,i,-1];p2=p[432][-1];theta=h[432][-1]
  A,B=[outline(pos,ang,*dims[434]),outline(p2,theta,*dims[432])]
  intersection=sh.Polygon(A).intersection(sh.Polygon(B))
  assert (not intersection.is_empty)==bool(i<2)
  for j in [0,1]:
   ax=axes(fig,x0,.433 if not j else .141,w,.45 if not j else .276)
   geometry(ax,(497,-220.05) if not j else (496.3,-219.86),5.20 if not j else 1.60)
   ax.imshow(bg,extent=ext,interpolation='bilinear',origin='upper',zorder=1)
   if j==0:
    line(ax,xy[1,i],ego,w=1.0);line(ax,p[432],'#ebeffa',w=1)
    car(ax,p2,np.pi/2-theta,*dims[432][::-1],aux,kind='truck')
    car(ax,pos,np.pi/2-ang,*dims[434][::-1],ego,z=11)
    label(ax,pos,'自车434',(-10,[27,20,16][i]),'#ffdf74')
    label(ax,p2+[3.2,0],'货车432',(4,-19))
    bar(ax,3,x0=.04,y0=.90)
   else:
    ax.text(.025,.83,'局部',va='center',ha='left',transform=ax.transAxes,fontsize=7.55,zorder=35,color='white',path_effects=halo)
   for c,b in [('#a4f0ff',B),('#ffda49',A)]:
    ax.add_patch(Polygon(b,fc=c,ec='none',alpha=.05 if not j else .38,zorder=12))
    ax.plot(*b.T,c=c,lw=.85 if not j else 1.15,zorder=14,path_effects=[pe.withStroke(linewidth=1.6 if not j else 2.2,foreground=ink)])
   if not intersection.is_empty:
    ax.add_patch(Polygon(np.asarray(intersection.exterior.coords),fc='#ff6d3b',ec='#6b2603',lw=.3,hatch='////',zorder=15))
   elif j:
    a,b=np.asarray(sh.shortest_line(sh.Polygon(A),sh.Polygon(B)).coords)
    ax.annotate('',xy=a,xytext=b,arrowprops=dict(arrowstyle='<->',lw=1.1,shrinkA=0,shrinkB=0,color='white',mutation_scale=7,path_effects=halo),zorder=18)
   if j:
    ax.plot(*np.array([[491.20,-221.12],[492.20,-221.12]]).T,lw=1.25,color='white',path_effects=halo,zorder=18)
    ax.text(492.43,-221.1,'1 m',va='center',fontsize=7.6,color='white',path_effects=halo,zorder=18)
  first=np.flatnonzero(g[1,i]<=0)
  labeltext=f'{(1+first[0])*.04:.2f} s 接触' if len(first) else '全程分离'
  fig.text(x0+w*.5,.066,labeltext+'   间隙 '+('-' if i<2 else '+')+f'{abs(g[1,i,-1]):.2f} m',ha='center',va='center',fontsize=8.9,color=color)
 for ext2 in ['png','svg','pdf']:fig.savefig(out/f'fig6.{ext2}',dpi=360)
