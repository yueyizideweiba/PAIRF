"""Shared print styling and calibrated world-coordinate map overlays."""
import sys,json,pickle,os,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from functools import lru_cache
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon,Ellipse,Patch,FancyBboxPatch,FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.ticker import MaxNLocator
from experiments.viz import background as BG
from experiments.prediction import conformal as CF
from PIL import Image
ROOT=Path("runs/journal")
OUT=ROOT/'figures'
for folder in (OUT,ROOT/'pdf',ROOT/'svg',ROOT/'tables',ROOT/'preview'):
    folder.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'SimSun','font.serif':['SimSun'],'font.sans-serif':['SimSun'],
 'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False,'font.size':10,'axes.linewidth':.75,
 'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False,'xtick.labelsize':9,
 'ytick.labelsize':9,'axes.formatter.useoffset':False,'axes.axisbelow':True,'legend.frameon':False,
 'legend.fontsize':9,'axes.titlepad':7,'xtick.major.size':3,'ytick.major.size':3,'lines.linewidth':1.55})
blue,red,green,gold,slate,purple='#245a91','#b53b31','#13836e','#d48a28','#526177','#7d5799'
colors=[slate,gold,green,purple,red,blue]
phasec=['#438777','#edbd59','#cf682e','#922e3f','#432240']
phases=['safe','warning','danger','occurrence','impact']
phname=['安全','预警','危险','未证可避','已接触']
domains=['inD','rounD','highD','exiD']
dslist=['highD','inD','rounD','exiD']
T=np.arange(1,16)*.2
cal=CF.load('runs/models/conformal_qtp_motion_95.json')
def save(fig,name,trim=True):
    for fmt,folder in [('pdf',ROOT/'pdf'),('svg',ROOT/'svg'),('png',OUT)]:
        fig.savefig(folder/(name+'.'+fmt),bbox_inches='tight' if trim else None,pad_inches=.055,dpi=350 if fmt=='png' else 250,facecolor='white')
    im=Image.open(OUT/(name+'.png'))
    im.thumbnail((1240,880));im.save(ROOT/'preview'/(name+'.png'))
    plt.close(fig)
    print(name,flush=True)
def table(rows,name):
    pd.DataFrame(rows).to_csv(ROOT/'tables'/(name+'.csv'),encoding='utf-8-sig',index=False)
def grid(ax,x=None,y=None,title=None,axis='y'):
    ax.grid(axis=axis,lw=.45,color='#d8dde0')
    if x:ax.set_xlabel(x)
    if y:ax.set_ylabel(y)
    if title:ax.set_title(title)
def line(c,ls='-',lw=1.7):return Line2D([],[],color=c,ls=ls,lw=lw)
def key(fig,labels,cs,cols=None,at=None,size=9):
    if at is None:
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        lowest=min(a.get_tightbbox(renderer).y0 for a in fig.axes if a.get_visible())
        at=(.5,(lowest-fig.dpi*.105)/fig.bbox.height)
    fig.legend([line(c) if isinstance(c,str) else c for c in cs],labels,ncol=cols or len(labels),loc='upper center',
               bbox_to_anchor=at,columnspacing=1.5,handletextpad=.45,fontsize=size,borderaxespad=0)
def phasekey(fig,n=4,**kwargs):key(fig,phname[:n],[Patch(color=c) for c in phasec[:n]],**kwargs)
@lru_cache(14)
def get(ds,j):
    return pickle.load((ROOT/f'{ds}_{j}.pkl').open('rb'))
@lru_cache(16)
def bg(ds,r):
    path=next(Path('highD_inD_exiD_rounD/'+ds+'-dataset').rglob('%02d_recordingMeta.csv'%r)).parent
    a,b=BG.load(ds,r,str(path))
    assert a is not None
    return a,b
def mapview(ax,d,x,z,hx,hz,scale=True):
    a,ext=bg(d['ds'],d['r'])
    ax.imshow(a,origin='upper',extent=ext,interpolation='bilinear',aspect='equal')
    ax.set_facecolor('#1a1d21')
    ax.set_xlim(x-hx,x+hx)
    ax.set_ylim((z+hz,z-hz) if d['ds']=='highD' else (z-hz,z+hz))
    ax.set_xticks([]);ax.set_yticks([])
    for sp in ax.spines.values():sp.set_visible(False)
    if scale:
        n=10 if hx>=26 else 5
        ax.plot([.05,.05+n/(hx*2)],[.075]*2,lw=1.6,color='white',transform=ax.transAxes,zorder=10)
        ax.text(.06+n/(hx*2),.075,str(n)+' m',va='center',color='white',fontsize=7.5,transform=ax.transAxes,zorder=10)
def car(ax,s,c,lab=False,loc=None,yaw=None):
    yaw=s.yaw if yaw is None else yaw
    f=np.array([np.sin(yaw),np.cos(yaw)])*s.dimensions[2]/2
    t=np.array([np.cos(yaw),-np.sin(yaw)])*s.dimensions[0]/2
    a=np.array(s.position if loc is None else loc)
    poly=[a+f+t,a+f-t,a-f-t,a-f+t]
    ax.add_patch(Polygon(poly,fc=c,ec='white',lw=.62,zorder=8))
    ax.plot(*np.array([a+f*.43+t*.84,a+f*.43-t*.84]).T,color='#18364d',lw=1.2,zorder=9)
    if lab:ax.annotate(str(s.track_id),a,xytext=(0,10),textcoords='offset points',ha='center',color='white',fontsize=8,zorder=10,bbox=dict(fc='#132535',ec='none',alpha=.68,pad=.7))
cmap=LinearSegmentedColormap.from_list('risk',['#254aa2','#08adbf','#f4e778','#f88b36','#b21c29'])
def field(d,j,i):
    return np.load(ROOT/f"{d['ds']}_{j}_{i}.npz")
def heat(ax,d,j,i,k='keep',zoom=1,aspect=None):
    data=field(d,j,i);r=d['rows'][i];f=r['f'];e=d['tr'][d['e']][f]
    x,z=e.position
    a,b,c,h=data['extent']
    hx=(b-a)/2*zoom;hz=(h-c)/2*zoom
    if aspect:hz=hx/aspect
    mapview(ax,d,x,z,hx,hz)
    v=data[k]
    ax.imshow(v,extent=[a,b,c,h],origin='lower',norm=Normalize(0,1),cmap=cmap,alpha=.84*np.clip(v/.065,0,1),interpolation='bilinear',zorder=3)
    for pid in r['ids']:car(ax,d['tr'][pid][f],'#72dfee')
    car(ax,e,'#ffbe36')
    return data
def colorbar(fig,pos):
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0,1),cmap=cmap),cax=fig.add_axes(pos))
    cb.ax.tick_params(labelsize=8);cb.set_label('接触风险',fontsize=9)
def track(d,p,f,end=75,start=0):
    return np.array([d['tr'][p][t].position for t in range(f+start,f+end+1) if t in d['tr'][p]])
def peak(d):return int(np.argmax([r['p'] for r in d['rows']]))
def timing(d):return np.array([r['f']-d['rows'][0]['f'] for r in d['rows']])/25
def ph(d):return np.array([phases.index(v['phase']) for v in d['rows']])
def phasebar(ax,d,y=0,h=1):
    t=timing(d)
    p=ph(d)
    edges=np.r_[0,1+np.where(np.diff(p)!=0)[0],len(p)]
    for i,j in zip(edges[:-1],edges[1:]):
        ax.add_patch(Rectangle((t[i],y),.08*(j-i),h,color=phasec[p[i]],lw=0))
    ax.set_xlim(0,10)
def curve(ax,d,labels=False):
    for k,c,ls in [('p',blue,'-'),('c',green,'--'),('u',red,':')]:
        ax.plot(timing(d),[r[k] for r in d['rows']],color=c,lw=1.45,ls=ls)
    ax.axhline(.05,color=slate,lw=.7,ls='-.')
    ax.set_ylim(0,max(.11,max(r['p'] for r in d['rows'])*1.08,max(r['c'] for r in d['rows'])*1.08))
    if max(r['p'] for r in d['rows'])<.01:
        ax.set_yscale('symlog',linthresh=.00001)
        ax.set_yticks([0,.0001,.001,.01,.05],['0','0.0001','0.001','0.01','0.05'])
    ax.set_xlim(0,10)
    if ax.get_yscale()=='linear':ax.yaxis.set_major_locator(MaxNLocator(4))
    grid(ax,'时间 / s','接触风险' if labels else None)
def phaselegend(fig):
    key(fig,['保持','舒适集最小值','紧急集最小值','风险阈值']+phname[:4],[blue,line(green,'--'),line(red,':'),line(slate,'-.')]+[Patch(color=c) for c in phasec[:4]],size=8.5)
