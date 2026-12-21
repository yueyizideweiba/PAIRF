from measures5 import *
from matplotlib.ticker import FuncFormatter
def instant(c,i,k):
    s=c.data[c.ids.index(i),[0,k]].astype('d')
    a,b=draws(256).T
    x=s[...,0,None]+s[...,2,None]*a+s[...,3,None]*b
    y=s[...,1,None]+s[...,15,None]*a+s[...,6,None]*b
    sn,cs=s[...,4,None],s[...,5,None]
    q=np.maximum.reduce((abs(x)/s[...,7,None],abs(y)/s[...,8,None],
                    abs(x*cs+y*sn)/s[...,9,None],abs(x*sn-y*cs)/s[...,10,None]))
    return (np.exp2(-q**2).mean(-1)*s[...,11]).sum(1)
def exposure():
    f,ax=layout(2,3,4.24,.39,.24,gap=.033,space=.06)
    diff=LinearSegmentedColormap.from_list('diff',['#09488f','#0088dd','#43dcea','#d7eee9','#ffde79','#ff8236','#ca3922'])
    for j,(key,i,origin,h,k) in enumerate([(X,95,[64,-26],16,9),(T,557,[94,-34],14,17)]):
        c=current(key)
        d=np.load(m.out/f'layer{i}.npz');x,z,a=d['x'],d['z'],d['ex']
        vals=instant(c,i,k);e=vals@weights(75)
        np.testing.assert_allclose(e,calc(c,i,k)[0],atol=1e-6)
        for l,u in enumerate(ax[j]):
            if not j:header(u,['(a) 同一起点的两种机动','(b) 各起点的暴露值变化','(c) 实际起点的逐时接近程度'][l])
            if l==2:
                pos=u.get_position()
                u.set_position([pos.x0+.048,pos.y0+.052,pos.width-.066,pos.height-.082])
                u.set(xlim=(0,3),ylim=(0,.75),xticks=[0,1,2,3],yticks=[0,.2,.4,.6])
                u.tick_params(labelsize=7.5,pad=2,length=2)
                u.spines[['top','right']].set_visible(False)
                u.grid(axis='y',color='#dce3eb',linewidth=.5)
                t=np.arange(1,76)*.04
                u.fill_between(t,*vals,alpha=.23,fc=['#218ece','#ec6634'][j])
                for v,col,sty in zip(vals,['#a26405','#087886'],['-','--']):
                    u.plot(t,v,c=col,ls=sty,lw=1.45)
                    u.scatter(3,v[-1],s=13,c=col,zorder=6,clip_on=False)
                u.text(1.54,-.127,'预测时距 / s',ha='center',fontsize=7.4)
                u.text(.03,.94,'风险场暴露值',color=ink,transform=u.transAxes,fontsize=8,va='top')
                u.text(.03,.78,'%.3f → %.3f'%tuple(e),color=['#005fa3','#b34920'][j],transform=u.transAxes,fontsize=9.2,va='top')
                continue
            if l==0:
                center=[61,-27.8] if not j else [90,-30]
                r=16.2 if j==0 else 14.5
                mapview(u,c,center,r)
                for future in c.pred[i][0][:8]:
                    u.plot(*np.vstack((c.cur[i].position,future)).T,lw=.7,alpha=.53,color='#acf875',zorder=4)
                for n,col,lin in [(0,ego,'-'),(k,cyan,'--')]:
                    path=c.xy[0,n]
                    track(u,path,col,lin,1.62)
                    u.add_patch(Polygon(corners(path[-1],c.yaw[0,n,-1],c.obj.dimensions[0],c.obj.dimensions[2]),ec=col,fc='none',lw=1.04,zorder=18))
                actor(u,c,c.e,(-27,-2) if not j else (-5,-18))
                actor(u,c,i,(21,8) if not j else (9,21))
                scale(u,r,4)
            else:
                r=h*.936
                mapview(u,c,origin,r)
                y=a[1]-a[0]
                u.imshow(y,extent=(x[0]-.125,x[-1]+.125,z[0]-.125,z[-1]+.125),origin='lower',interpolation='bilinear',cmap=diff,alpha=.84*(1-np.exp(-abs(y)/.016)),vmin=-.16,vmax=.16,zorder=2)
                u.scatter(*c.center,s=68,lw=1.2,facecolor='none',ec='white',zorder=20,path_effects=[pe.withStroke(linewidth=1.6,foreground=ink)])
                leader(u,c.center,'起点  %+.3f'%(e[1]-e[0]),(-36,-6) if j==0 else (31,28))
                scale(u,r,4)
    cb=f.colorbar(mpl.cm.ScalarMappable(cmap=diff,norm=Normalize(-.16,.16)),cax=f.add_axes([.557,.045,.355,.019]),orientation='horizontal',ticks=[-.16,-.08,0,.08,.16])
    cb.outline.set_visible(False);cb.ax.tick_params(labelsize=7.5,pad=.8,length=2)
    f.text(.54,.048,'减小',ha='right',va='center',fontsize=8);f.text(.931,.048,'增大',ha='left',va='center',fontsize=8)
    keylines(f,[('保持',ego,'-'),('组合动作',cyan,'--'),('邻车预测','#acf875','-')],x=.233,y=.19,sz=7.75)
    save(f,'exposure5')
def maneuver():
    key=('exiD',79,197,5150);c=current(key);i=195;j=1
    assert c.sel==19 and c.tab.hit[16] and not c.tab.hit[19]
    f,ax=layout(1,4,1.96,.266,.22,gap=.021)
    import real5
    actual=real5.b[0][['xCenter','yCenter']].values
    for a,k,hdr in zip(ax[0],[0,3,16,19],['(a) 保持','(b) 仅制动','(c) 仅转向','(d) 制动并转向']):
        g=gap(c,i,k,j);h=np.flatnonzero(g<=0);t=h[0] if len(h) else 71
        header(a,hdr+'  %.2f s'%((t+1)*.04))
        loc=c.xy[j,k,t];p=c.gt[i][t,:2]
        center=(loc+p)*.5 if k<16 else c.gt[i][71,:2]+[.1,.26]
        rad=9.3;mapview(a,c,center,rad)
        track(a,actual[:t+2],WHT,':',1.12)
        track(a,c.xy[j,k,:t+1],ego,lw=1.42)
        track(a,c.gt[i][:t+1,:2],cyan,'--',1.33)
        edge='#ff7653' if len(h) else WHT
        actor(a,c,c.e,(12,21) if k!=19 else (27,19),edge=edge,pos=loc,yaw=c.yaw[j,k,t])
        actor(a,c,i,(7,-19),edge=edge,pos=p,yaw=c.gt[i][t,2])
        if len(h):
            from shapely.geometry import Polygon as Shape
            def box5(u,p,y):
                w,_,l=c.cur[u].dimensions
                return Shape(corners(p,y,w,l))
            sec=box5(c.e,loc,c.yaw[j,k,t]).intersection(box5(i,p,c.gt[i][t,2]))
            assert not sec.is_empty
            a.scatter(*sec.centroid.coords[0],s=39,ec='white',fc='#e24326',lw=.9,zorder=27)
        note(a,.046,.91,'首次相交' if len(h) else '全程分离')
        scale(a,rad,3)
        print(hdr,t,g[t],g.min(),p,loc)
    keylines(f,[('197 号车实测轨迹',WHT,':'),('197 号车假设路径',ego,'-'),('195 号车实测轨迹',cyan,'--')],y=.119)
    save(f,'maneuver5')
def interaction():
    d=np.load(m.out/'snapshot5_signal_979.npz')
    t=int(d['stop']);assert t==112 and d['gaps'][0,t,5]<0 and d['gaps'][1].min()>0
    f,ax=layout(2,1,4.54,.265,.04,space=.043)
    for j,u in enumerate(ax[:,0]):
        q=d['states'][j]
        pos=u.get_position()
        hw=40;hy=hw*pos.height*4.54/(pos.width*width)
        u.set(xlim=(-5,75),ylim=(-hy,hy),xticks=[],yticks=[])
        u.set_aspect('equal');u.set_autoscale_on(False)
        u.set_facecolor('#c0ceb9');u.spines[:].set_visible(False)
        u.axhspan(-3.65,3.65,color='#515e6a')
        x=q[0,3,0]
        u.axvspan(x-1.825,x+1.825,color='#515e6a')
        for sign in [-1,1]:
            u.plot([-5,x-1.825,np.nan,x+1.825,75],[sign*3.65]*5,c=WHT,lw=.75)
            u.plot([x+sign*1.825]*5,[-hy,-3.65,np.nan,3.65,hy],c=WHT,lw=.75)
        for o,col,ls in [(2,'#ff9263',':'),(0,ego,'-'),(3,cyan,'--')]:
            p=q[:t+1,o,:2];track(u,p,col,ls,1.48,False)
            for v in (0,40,80):
                xx,yy=p[v]
                if -4<xx<74 and abs(yy)<hy-1:
                    u.scatter(xx,yy,fc=col,s=13,lw=.55,ec=ink,zorder=12)
            edge=('#ff7750' if j==0 and o in [2,3] else WHT)
            car(u,p[-1],q[t,o,4],1.85,4.6,col,kind={0:'gold',2:'white',3:'green'}[o],z=15)
            u.add_patch(Polygon(corners(p[-1],q[t,o,4],1.85,4.6),ec=edge,fc='none',lw=.81,zorder=17))
            off=[{0:(-14,23),2:(-22,24),3:(34,-21)},{0:(28,-21),2:(-20,24),3:(39,-2)}][j][o]
            leader(u,p[-1],{0:'自车 E',2:'后车 R',3:'横穿车 C'}[o],off)
        u.text(.02,.88,['(a) 只评价自车与邻车的冲突','(b) 同时核查邻车之间的冲突'][j],transform=u.transAxes,fontsize=9.35,color='#122d37')
        u.text(.977,.092,['4.48 s　R 与 C 首次接触','4.48 s　C 已通过，R 尚未到达'][j],ha='right',transform=u.transAxes,fontsize=8.55,color='#122d37')
        scale(u,hw,5)
    keylines(f,[('自车 E',ego,'-'),('后车 R','#ff9263',':'),('横穿车 C',cyan,'--')],y=.123)
    save(f,'signal979')
if __name__=='__main__':
    interaction();maneuver();exposure()
