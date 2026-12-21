"""Field renderers. No scene-wise ranks, overlap cutouts or truth outlines."""
from scene_data import *
from scipy.ndimage import gaussian_filter
from matplotlib.patches import FancyArrowPatch
palette=LinearSegmentedColormap.from_list('PAIRF',[(0.,'#253080'),(.16,'#3274e0'),(.34,'#20d7f5'),(.56,'#62e4ad'),(.75,'#ffe765'),(.92,'#ff974c'),(1.,'#fc5a36')])
def base(a,c,origin,hx,ratio):
    road(a,c,*origin,hx,hx/ratio,actor=False)
def cars(a,c):
    for i in c.ids+[c.e]:
        s=c.cur[i]
        co=ego if i==c.e else (target if i==c.p else aux)
        car(a,s.position,s.yaw,s.dimensions[0],s.dimensions[2],co,z=12)
def bar(a,hx,n=5):
    a.plot([.045,.045+n/(hx*2)],[.083]*2,lw=1.5,color='white',transform=a.transAxes,zorder=18,path_effects=[pe.withStroke(linewidth=2.8,foreground=ink)])
    a.text(.065+n/(hx*2),.083,str(n)+' m',va='center',color='white',fontsize=7.3,transform=a.transAxes,zorder=20,path_effects=[pe.withStroke(linewidth=1.7,foreground=ink)])
def track(a,xy,col,ls='-',lw=1.2,tip=True):
    xy=np.asarray(xy)
    e=[pe.withStroke(linewidth=lw+1,foreground='#14202e',alpha=.92)]
    a.plot(*xy.T,color=col,ls=ls,lw=lw,zorder=7,path_effects=e)
    if tip and np.linalg.norm(xy[-1]-xy[0])>.6:
        a.scatter(*xy[-1],s=10,fc=col,ec=ink,zorder=8,lw=.45)
def overlay(a,x,z,v,top=1.,sigma=.75):
    # The simulator computes future samples even at origins already overlapping at time 0.
    # Rendering a full diagnostic surface doesn't change the valid domain used by the metrics.
    h=(x[1]-x[0])*.5
    v=gaussian_filter(v.astype(float),sigma/(2*h),mode='nearest',truncate=3)
    q=np.clip(v/top,0.,1.)
    a.imshow(q,extent=(x[0]-h,x[-1]+h,z[0]-h,z[-1]+h),origin='lower',cmap=palette,vmin=0,vmax=1,
             alpha=.72*(1-np.exp(-q/.14)),interpolation='bilinear',aspect='equal',zorder=2)
def header(a,t):
    a.set_title(t,fontsize=8.85,pad=5,color=ink,weight='bold')
def legend(f,x,y,w,top=1):
    c=f.colorbar(mpl.cm.ScalarMappable(cmap=palette,norm=Normalize(0,top)),cax=f.add_axes([x,y,w,.016]),orientation='horizontal',ticks=[0,top/2,top])
    c.outline.set_visible(False)
    c.ax.tick_params(labelsize=7.5,pad=.9)
def scenes():
    H=4.88
    f,ax=plt.subplots(4,4,figsize=(width,H))
    f.subplots_adjust(left=.003,right=.997,top=.949,bottom=.081,wspace=.029,hspace=.052)
    for j,(name,hx,dx,dz) in enumerate(frames):
        c=view(name)
        origin=c.center+[dx,dz]
        with np.load(home/'cache'/f'plates_{name}.npz') as g:
            for k,a in enumerate(ax[j]):
                ratio=a.get_position().width*width/(a.get_position().height*H)
                base(a,c,origin,hx,ratio)
                if k==0:
                    tag(a,.021,.97,f'{name}  {c.rid}/{c.f}',fs=7.4)
                    bar(a,hx)
                    track(a,[c.center,c.center+3*np.array(c.obj.velocity)],ego,'--',1.15)
                    for i in c.ids:
                        track(a,[c.tr[i][t].position for t in range(c.f,c.f+76)],'#71F7FF','-',.98)
                else:
                    overlay(a,g['x'],g['z'],g['scores'][k-1],[10.,6.,1.][k-1])
                cars(a,c)
                if not j:header(a,['(a)  实测邻车与自车外推','(b)  DRIFT-PDE','(c)  GSSM','(d)  PAIRF'][k])
                if j==3 and k:legend(f,a.get_position().x0+.014,.042,a.get_position().width-.028,[10.,6.,1.][k-1])
    f.text(.12,.045,'黄色为自车，青线为实测',fontsize=7.3,ha='center',va='center')
    save(f,'legacy_07_scenes')

def residual(short=False):
    specs=[('rounD',23.,6.,10.),('exiD',26.,10.,-3.),('switch',20.,0.,-4.)]
    if short:specs=specs[:1]
    H=2.17 if short else 4.88
    f,axes=plt.subplots(len(specs),4,figsize=(width,H),squeeze=False)
    f.subplots_adjust(left=.003,right=.997,top=1-.23/H,bottom=.32/H,wspace=.024,hspace=.05)
    for j,(key,hx,dx,dz) in enumerate(specs):
        c=data(key)
        g=c.field
        for k,a in enumerate(axes[j]):
            ratio=a.get_position().width*width/(a.get_position().height*H)
            if k==3:
                from replay import geometry
                scores=np.array(c.row['pair'])
                W=(1-(1-scores).prod(-1)).max(0)
                G=(scores-scores[:,:1]).max((0,2))
                b=np.argmin(np.where(G<=.02,W,np.inf))
                assert abs(W[b]-g['raw'][4])<1.e-5
                pos,yaw=geometry([c.obj],np.arange(1,76)/25)
                path=pos[0,0]
                center=.5*(path[0,-1]+path[b,-1])
                base(a,c,center,15.5,ratio)
                for i in c.ids:
                    z=c.tr[i][c.f+75];o=c.cur[i]
                    car(a,z.position,z.yaw,o.dimensions[0],o.dimensions[2],target if i==c.p else aux,z=9)
                for idx,col in [(0,ego),(b,plum)]:
                    track(a,path[idx],col,'--' if not idx else '-',1.34)
                    o=c.obj
                    car(a,path[idx,-1],yaw[0],o.dimensions[0],o.dimensions[2],col,z=12)
                tag(a,.023,.965,f'制动 {2*b} m/s²',fs=7.85)
                if not j:header(a,'(d)  3 秒末的自车位置')
                bar(a,15.5)
                continue
            base(a,c,c.center+[dx,dz],hx,ratio)
            idx=[1,4,5][k]
            overlay(a,g['x'],g['z'],g['scores'][idx],1.,.75)
            cars(a,c)
            if k==0:bar(a,hx)
            if not j:header(a,['(a)  保持原速','(b)  受限最低分值','(c)  可降低的分值'][k])
            tag(a,.023,.965,(f'{c.e}   ' if k==0 else '')+f"原位 {g['raw'][idx]:.3f}",fs=7.9)
    f.text(.005,.135/H,'末列黄色为保持，蓝色为受限制动',ha='left',va='center',fontsize=8.1)
    legend(f,.51,.185/H,.464)
    save(f,'legacy_09_sensitivity' if short else 'legacy_S9_smooth')
if __name__=='__main__':
    from field_scenes import plates,slices
    plates();slices();slices(True)
