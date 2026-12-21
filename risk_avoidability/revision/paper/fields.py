from art import *
from replay import choose
views=[('inD',28,0,-4),('rounD',40,0,12),('highD',45,-1,5),('exiD',42,6,0)]
def keybar(f,pos=.031,shift=.009):
    cb=f.colorbar(mpl.cm.ScalarMappable(cmap=cm,norm=Normalize(0,1)),cax=f.add_axes([.64,pos,.339,.013]),orientation='horizontal',ticks=[0,.25,.5,.75,1])
    cb.outline.set_visible(False);cb.ax.tick_params(labelsize=7.5,pad=1)
    f.text(.617,pos+.005,'分值',ha='right',va='center',fontsize=7.7)
    f.legend(handles=[Patch(fc=co,ec=ink,lw=.35,label=nm) for co,nm in [(ego,'自车'),(target,'主要邻车'),(aux,'其他邻车')]]+[Line2D([],[],ls='-',c=ink,label='历史轨迹')],
             loc='lower left',bbox_to_anchor=(0,shift),columnspacing=1.1,ncol=4,handlelength=1.25,handletextpad=.45)
def local(c,scale=1.):
    # Exposure of the neighborhood to scoring origins that are initially free.
    # Normalized quadrature, truncated at 3 sigma; no normalization by scene maximum.
    from scipy.ndimage import gaussian_filter
    g=c.field
    dx=g['x'][1]-g['x'][0]
    sig=scale*c.obj.dimensions[0]/dx
    m=(~g['mask']).astype(float)
    v=gaussian_filter(g['scores']*m,(0,sig,sig),truncate=3.,mode='constant')
    den=gaussian_filter(np.ones_like(m),sig,truncate=3.,mode='constant')
    assert np.all(v[4]<=v[1]+1e-8)
    c.field=dict(g,scores=v/den,mask=np.zeros_like(g['mask']))
    return g
def plate(avg=True):
    H=5.54
    f,ax=plt.subplots(4,3,figsize=(width,H))
    f.subplots_adjust(left=.006,right=.994,top=.954,bottom=.078,wspace=.029,hspace=.065)
    for j,(name,hx,dx,dz) in enumerate(views):
        c=data(name);x,z=c.center
        if avg:orig=local(c)
        for k,a in enumerate(ax[j]):
            h=[0,1,4][k]
            ratio=a.get_position().width*width/(a.get_position().height*H)
            road(a,c,x+dx,z+dz,hx,hx/ratio,heat=h,scale=k==0,trail=k==0)
            tag(a,.027,.95,f'{name}  {c.rid}/{c.f}' if k==0 else f"原位 {c.field['raw'][h]:.3f}",fs=7.7)
            if k==0:
                for i in (c.e,c.p):
                    off={'inD':[(11,4),(13,-1)],'exiD':[(-12,5),(13,-4)],'rounD':[(-13,7),(12,-4)],'highD':[(12,6),(-3,-9)]}[name][int(i==c.p)]
                    a.annotate(str(i),c.cur[i].position,xytext=off,textcoords='offset points',ha='center',va='center',
                               fontsize=7.4,color=ego if i==c.e else target,bbox=dict(fc='#0E2030',ec='none',pad=.7,alpha=.9),zorder=20)
        if avg:c.field=orig
        if not j:
            for a,t in zip(ax[j],['(a)   静止试车与邻车扫掠','(b)   匀速保持','(c)   个体约束下的最小剩余风险']):
                a.set_title(t,fontsize=8.65,pad=4)
    keybar(f,.039,.012)
    save(f,'S7_exposure' if avg else 'S1_raw')
if __name__=='__main__':plate();plate(False)
