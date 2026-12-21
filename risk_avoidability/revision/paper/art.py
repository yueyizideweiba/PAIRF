"""Scientific plots at 176 mm, using world coordinates for both images and overlays."""
from pathlib import Path
import sys, pickle, math, json
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parents[1]))
from experiments.viz import background as BG
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Ellipse, Rectangle, FancyBboxPatch,FancyArrowPatch,Patch
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap,Normalize,to_rgb
from functools import lru_cache
import numpy as np,pandas as pd
from types import SimpleNamespace as NS
from scipy.spatial import ConvexHull
from scipy.stats import norm
out=home/'figures'
root=home.parent/'results'
ink='#152638';grey='#526574';blue='#1664AB';red='#C54D39';teal='#007C71';gold='#CB7D10';violet='#7563AC'
ego='#FFC947';target='#BCF047';aux='#F2F7FA';plum='#75BDFF';indigo='#142746'
cm=LinearSegmentedColormap.from_list('risk',[(0,'#213A9C'),(.06,'#346EF0'),(.20,'#22CAF8'),(.44,'#42E0C6'),(.74,'#D5EF65'),(.92,'#FFCC42'),(1,'#FF774B')])
width=176/25.4
mpl.rcParams.update({'font.family':['SimSun'],'axes.unicode_minus':False,'text.parse_math':False,'font.size':8.3,'axes.labelsize':8.3,
        'axes.linewidth':.55,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#657789','text.color':ink,
        'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'xtick.major.size':2.4,'ytick.major.size':2.4,
        'xtick.labelsize':7.6,'ytick.labelsize':7.6,'legend.frameon':False,'axes.axisbelow':True,'legend.fontsize':7.8,
        'pdf.fonttype':42,'svg.fonttype':'path','lines.linewidth':1.25,'savefig.facecolor':'white',
        'grid.linewidth':.48,'grid.color':'#D6DDE2'})
def save(fig,name):
    for ext in ('pdf','png','svg'):fig.savefig(out/f'{name}.{ext}',dpi=375)
    plt.close(fig)
@lru_cache(6)
def data(k):
    with (home/'cache'/f'{k}.pkl').open('rb') as fp:c=NS(**pickle.load(fp))
    c.obj=c.cur[c.e]
    src=home/'cache/coherent'/f'{c.ds}_{c.rid}.json'
    entries=json.loads(src.read_text())['cases'] if not k.startswith('old') else [dict(ego=c.e,rows=c.series)]
    c.series=next(v['rows'] for v in entries if v['ego']==c.e and any(z['frame']==c.f for z in v['rows']))
    c.row=next(z for z in c.series if z['frame']==c.f)
    assert c.ids==c.row['ids']
    c.p=c.ids[np.argmax(np.max(np.array(c.row['pair'])[:,0],axis=0))]
    c.center=np.array(c.obj.position)
    path=home/'cache'/f'field_{k}.npz'
    c.field=dict(np.load(path)) if path.exists() else {}
    path=next(Path('highD_inD_exiD_rounD/'+c.ds+'-dataset').rglob('%02d_recordingMeta.csv'%c.rid)).parent
    c.bg,c.ext=BG.load(c.ds,c.rid,str(path))
    c.name=k
    return c

def shade(col,frac):
    return tuple(np.array(to_rgb(col))*(1-abs(frac))+max(0,frac))
@lru_cache(5)
def symbol(key):
    """The source PNG is embedded unchanged. Set a drawing clip for the white page around the symbol."""
    import cv2
    pixels=plt.imread(home/'assets'/(key+'.png'))
    outline,_=cv2.findContours((pixels[:,:,:3].min(2)<.86).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    mask=cv2.approxPolyDP(max(outline,key=cv2.contourArea),.95,True).reshape(-1,2)
    v=(mask+.5)/np.array(pixels.shape[1::-1])-.5
    return pixels,v*[1.,-1.]

def car(a,xy,yaw,w,l,col,edge='white',z=9,rich=True,kind=None):
    if l<1.3:
        a.add_patch(Circle(xy,.36,fc=col,ec=edge,lw=.4,zorder=z));return
    # Artwork faces left. Align its nose to the measured longitudinal direction.
    key=kind or ('truck' if l/w>3.1 or (l>7.5 and edge=='white') else {ego:'gold',target:'green',plum:'blue',aux:'white'}.get(col,'blue'))
    pixels,v=symbol(key)
    ratio=pixels.shape[1]/pixels.shape[0]
    body=mpl.transforms.Affine2D().rotate(1.5*np.pi-yaw).translate(*xy)+a.transData
    # Fit the source inside the physical box by a similarity transform. The cab
    # and box have separate dimensions on long vehicles. All units are metres.
    h=min(w,l/ratio)
    span=h*ratio
    shift=0.
    if key=='truck' and l>1.08*span:
        shift=(span-l)*.5
        v=v.copy()
        v[:,0]=np.minimum(v[:,0],-.105)
        nose=-.5*l+.395*span
        def rect(x,y,dx,dy,fill,border='none',lw=.3,level=-.03):
            a.add_patch(Rectangle((x,y),dx,dy,facecolor=fill,edgecolor=border,lw=lw,
                                  transform=body,zorder=z+level,joinstyle='round'))
        rect(nose-.08*h,-.29*h,.54*h,.58*h,'#263647')
        t=nose+.13*h
        length=.5*l-t
        for u in (.19,.36,.53):
            for sign in (-1,1):
                rect(.5*l-u*h,(.44*sign-.051)*h,.13*h,.102*h,'#0F202D')
        rect(t,-.45*h,length,.9*h,'#B3C3D1','#253544',.43)
        rect(t+.055*h,-.39*h,length-.11*h,.78*h,'#E3EBF0','#818F9D',.2)
        rect(t+.06*h,.265*h,length-.12*h,.10*h,'#FBFEFF')
        rect(t+.06*h,-.385*h,length-.12*h,.115*h,'#BCCDD9')
        for x in np.arange(t+.3*h,.5*l-.20*h,.3*h):
            rect(x,-.34*h,.023*h,.68*h,'#C2D3DE')
        for sign in (-1,1):
            rect(.5*l-.055*h,(sign*.33-.07)*h,.055*h,.14*h,'#BF4823')
    xf=mpl.transforms.Affine2D().scale(span,h).translate(shift,0)+body
    p=Polygon(v,closed=True,ec=col if edge=='white' and col in (target,ego,plum) else edge,fc='none',
              lw=.82 if edge=='white' else .48,transform=xf,zorder=z-.01,joinstyle='round')
    a.add_patch(p)
    asp=a.get_aspect()
    im=a.imshow(pixels,extent=(-.5,.5,-.5,.5),origin='upper',transform=xf,interpolation='lanczos',zorder=z,aspect=asp)
    im.set_clip_path(p)
    im.set_clip_box(a.bbox)

def road(a,c,x,z,hx,hz,heat=None,actor=True,label=False,scale=True,trail=True,focus=None):
    a.set(xlim=(x-hx,x+hx),ylim=(z+hz,z-hz) if c.ds=='highD' else (z-hz,z+hz))
    a.set_facecolor('#111E30')
    # Orthophoto and model output share world coordinates, with no geometric image retouching.
    a.imshow(c.bg,extent=c.ext,origin='upper',interpolation='bilinear',alpha=.88 if heat is None else .84,aspect='equal',zorder=0)
    a.set(xticks=[],yticks=[])
    for sp in a.spines.values():sp.set_visible(False)
    if heat is not None:
        g=c.field
        v=g['scores'][heat]
        X,Y=g['x'],g['z']
        h=(X[1]-X[0])/2
        a.imshow(v,extent=[X[0]-h,X[-1]+h,Y[0]-h,Y[-1]+h],cmap=cm,origin='lower',norm=Normalize(0,1),
                 alpha=.62*(1-np.exp(-v/.024))*(~g['mask']),interpolation='bilinear',zorder=1)
    if not actor:return
    for i in c.ids[::-1]+[c.e]:
        s=c.cur[i]
        col=ego if i==c.e else target if i==c.p else plum if (c.e,i) in [(556,557),(77,76)] else aux
        if trail:
            t=np.array([c.tr[i][j].position for j in range(c.f-50,c.f+1) if j in c.tr[i]])
            a.plot(*t.T,c=col,lw=1.25 if i in [c.e,c.p] else .85,zorder=4,path_effects=[pe.withStroke(linewidth=1.9,foreground='#102039')])
        car(a,s.position,s.yaw,s.dimensions[0],s.dimensions[2],col,kind='truck' if s.cls in ('truck','bus','trailer') else None)
    if label:
        for i in [c.e,c.p]:
            s=c.cur[i]
            a.annotate(str(i),s.position,xytext=(0,8),textcoords='offset points',color='white',ha='center',fontsize=7.6,zorder=20,
                       bbox=dict(fc='#102039',ec='none',alpha=.87,pad=.7))
    if scale:
        n=10 if hx>=23 else 5
        a.plot([.045,.045+n/(hx*2)],[.085]*2,lw=1.3,color='white',transform=a.transAxes,zorder=18,path_effects=[pe.withStroke(linewidth=2.5,foreground=ink)])
        a.text(.065+n/(hx*2),.085,str(n)+' m',va='center',color='white',fontsize=7.1,transform=a.transAxes,zorder=20,path_effects=[pe.withStroke(linewidth=1.6,foreground=ink)])
def path(a,c,idx,k=0,dt=0,gt=False):
    if gt:v=[c.tr[idx][f].position for f in range(c.f,c.f+76) if f in c.tr[idx]]
    elif idx==c.e:v=np.vstack((c.obj.position,c.exz[dt,k]))
    else:
        xy,cov,p=c.pred[idx]
        v=np.vstack((c.cur[idx].position,xy[np.argmax(p[:-1])]))
    col='white' if gt else ego if idx==c.e else target
    a.plot(*np.array(v).T,color=col,zorder=6,lw=1.15,ls=':' if gt else (0,(3,1.4)),path_effects=[pe.withStroke(linewidth=1.8,foreground=ink)])
def tag(a,x,y,t,color='white',ha='left',fs=7.8):
    a.text(x,y,t,transform=a.transAxes,va='top',ha=ha,fontsize=fs,color=color,zorder=21,
           bbox=dict(fc='#0E2030',ec='none',alpha=.88,pad=1.3))
