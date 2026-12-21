"""Metric plan views and linked explanatory graphics, all labels in SimSun."""
from scenes import *
from shapely import get_parts
import replan as rx
WHT='#fcfcfe'
def note(a,x,y,label,col='white',size=8,align='left'):
    a.text(x,y,label,va='center',ha=align,fontsize=size,c=col,zorder=32,transform=a.transAxes,path_effects=[pe.withStroke(linewidth=2.2,foreground='#0d202e')])
def leader(a,pos,text,offset=(0,13),co='white',size=8):
    a.annotate(text,pos,xytext=offset,textcoords='offset points',va='center',ha='center',fontsize=size,color=co,zorder=35,annotation_clip=True,
               path_effects=[pe.withStroke(linewidth=2,foreground=ink)],arrowprops=dict(arrowstyle='-',color=co,lw=.6,shrinkA=1,shrinkB=4,path_effects=[pe.withStroke(linewidth=1.35,foreground=ink)]))
def entity(a,s,pos,yaw,col,txt,offset,edge=None):
    x,y=pos;w,_,l=s.dimensions
    if s.cls=='pedestrian':
        a.scatter(x,y,c='#ff998e',marker='o',s=13,ec='white',lw=.52,zorder=15)
    elif s.cls in ('motorcycle','bicycle'):
        a.add_patch(Polygon(corners((x,y),yaw,w,l),fc='#5ed4fe',ec='white',lw=.56,zorder=14))
        a.scatter(x,y,c=ink,s=3,zorder=15)
    elif l>6.5 or l/w>=3.4:
        # Vector articulated vehicle. Fixed cab length proportional to width.
        tf=mpl.transforms.Affine2D().rotate(np.pi/2-yaw).translate(x,y)+a.transData
        def rect(x,y,u,v,c,ec=ink):
            a.add_patch(Rectangle((x,y),u,v,facecolor=c,edgecolor=ec,transform=tf,lw=.32,zorder=15))
        cab=min(1.28*w,l*.37)
        rect(-l/2,-w*.4,l,w*.8,ink)
        rect(-l/2,-.5*w,l-cab-.16*w,w,'#cddbe3')
        rect(-l/2+.09*w,-.37*w,l-cab-.35*w,.73*w,'#f4f7f5','#91aabd')
        for v in np.arange(-l/2+.38*w,l/2-cab-.2*w,.38*w):rect(v,-w*.35,.012*w,.7*w,'#c2d1de','#c2d1de')
        rect(l/2-cab,-.47*w,cab,.94*w,col if col!=aux else '#f58c50')
        rect(l/2-.36*cab,-.4*w,.17*cab,.8*w,ink)
    else:
        car(a,pos,yaw,w,l,col,kind={aux:'white',target:'green',ego:'gold',plum:'blue'}.get(col,'blue'),z=14)
    if edge:a.add_patch(Polygon(corners((x,y),yaw,w,l),ec=edge,fc='none',lw=1.05,zorder=21))
    if txt:leader(a,pos,txt,offset,ego if col==ego else WHT)
def actor(a,c,i,offset,txt=None,co=None,edge=None,pos=None,yaw=None):
    s=c.cur[i];co=co or (ego if i==c.e else target)
    if txt is None:txt=('自车' if i==c.e else '')+str(i)
    entity(a,s,pos if pos is not None else s.position,yaw if yaw is not None else s.yaw,co,txt,offset,edge)
def scale(a,h,unit=5):bar(a,h,unit)
def lanes(a,c,co='#b4f3fa'):
    for poly in get_parts(m.surface(c.ds,c.rid)):
        for l in [poly.exterior,*poly.interiors]:a.plot(*l.xy,color=co,lw=.64,alpha=.88,zorder=3)
def mapview(a,c,pt,h):
    scene(a,c,pt,h)
    a.set_autoscale_on(False)
def reg():
    c=get(I)
    f,ax=layout(1,2,2.64,.04,.24)
    for j,a in enumerate(ax[0]):
        h=23.8;mapview(a,c,[57,-32],h)
        header(a,['(a) 原始中心与车道边界','(b) 当前参与者与随后 3 s 实测轨迹'][j])
        if not j:lanes(a,c)
        for i,off,txt,co in [(211,(-29,1),'自车211',ego),(5,(13,13),'停放5',aux),(210,(-19,7),'210',aux),(208,(17,-9),'行人208',aux),(209,(2,15),'骑行209',target),(207,(-21,6),'行人207',aux)]:
            s=c.cur[i]
            if j:
                if i!=211:track(a,np.vstack([s.position,c.gt[i][:,:2]]),cyan if i!=209 else mint,'--',.96)
                actor(a,c,i,off,txt,co)
            else:
                if s.cls not in rc.dims:a.add_patch(Polygon(corners(s.position,s.yaw,*s.dimensions[::2]),fc='none',ec=co,lw=.8))
                a.scatter(*s.position,s=12,marker='+',c='#ffda56',zorder=17)
                leader(a,s.position,txt,off)
        scale(a,h)
    save(f,'register')
def gt_fields():
    f,ax=layout(2,3,3.93,.45,.24,gap=.026,space=.052)
    for j,key in enumerate([I,R]):
        c=get(key);d=np.load(m.out/('spatial_'+str(c.e)+'.npz'))
        for col,a in enumerate(ax[j]):
            if not j:header(a,['(a) 实测未来回放','(b) TUM 逐时重叠峰值','(c) 三秒首次接触累计'][col])
            mapview(a,c,c.center,14)
            if col:paint(a,d['x'],d['z'],d['score'][col])
            a.contour(d['x'],d['z'],d['score'][0],levels=[.5],colors=['#fffef0'],linewidths=.85,zorder=4)
            if col==0:a.contourf(d['x'],d['z'],d['score'][0],levels=[.5,2],colors=['#52bcef'],alpha=.43,zorder=3)
            if not j:
                actor(a,c,211,(-19,15));actor(a,c,5,(12,14),'停放5',aux)
                if min(a.get_ylim())<c.cur[208].position[1]:actor(a,c,208,(18,8),'行人208',aux)
            else:
                actor(a,c,37,(-10,-16));actor(a,c,39,(7,15))
                actor(a,c,38,(18,-7),'货车38',aux)
            scale(a,14)
    colors(f,.57,1,.378)
    f.text(.015,.047,'白线为回放接触区边界　　黄车为观测起点',ha='left',fontsize=8)
    save(f,'matches')
def paired():
    c=get(D);i=65
    s,M=inputs([c.obj],[c.cur[i]],[c.pred[i]])
    s=s[0,[0,6]].astype(float)
    u,v=draws(128).T
    x=s[...,0,None]+u*s[...,2,None]+v*s[...,3,None]
    y=s[...,1,None]+u*s[...,15,None]+v*s[...,6,None]
    gaps=np.maximum.reduce([abs(x)-s[...,7,None],abs(y)-s[...,8,None],abs(x*s[...,5,None]+y*s[...,4,None])-s[...,9,None],abs(x*s[...,4,None]-y*s[...,5,None])-s[...,10,None]])
    hit=gaps.min(2)<=0
    f,ax=layout(1,4,1.97,.21,.23)
    for j in (0,1):
        valid=hit[j]&~hit[1-j]
        weight=(valid*s[0,:,0,11,None]).sum()/128
        k=np.argmax(s[0,:,0,11]*valid.sum(1))
        js=np.where(valid[k])[0];margin=gaps[1-j,k].min(0)[js]
        n=js[np.argmin(abs(margin-np.median(margin)))]
        t=np.flatnonzero(gaps[j,k,:,n]<=0)[0]
        paths=c.xy[1,[0,3]]
        p=np.c_[x[0,k,:,n],y[0,k,:,n]]@M[0].T+paths[0]
        h=c.yaw[1,0,t]+np.arctan2(s[0,k,t,4],s[0,k,t,5])
        print('paired',j,k,n,t,weight,flush=True)
        for b in (0,1):
            a=ax[0,2*j+b];pt=paths[b,t]
            mapview(a,c,(paths[:,t].mean(0)+p[t])*.5,9.25)
            track(a,paths[b,:t+1],ego);track(a,p[:t+1],cyan)
            edge=coral if b==j else white
            sign=1 if pt[1]>=p[t,1] else -1
            actor(a,c,66,(0,sign*22),edge=edge,pos=pt,yaw=c.yaw[1,b*3,t]);actor(a,c,i,(0,-sign*22),edge=edge,pos=p[t],yaw=h)
            note(a,.04,.925,'%.2f s  '%((t+1)/25)+('接触' if j==b else '分离'))
            header(a,['(a) 甲　保持','(b) 甲　制动','(c) 乙　保持','(d) 乙　制动'][2*j+b])
    foot(f,'样本甲　消除接触                                      样本乙　新增接触')
    save(f,'joint')
def replay():
    c=get(T);o=c.obj;k=c.ref
    assert k==17 and c.sel==0
    print('contact min',c.margin[:,1,k],c.ids,flush=True)
    i=c.ids[c.margin[:,1,k].argmin()]
    obs=c.cur[i];gt=c.gt[i];ang=c.yaw[1,k];dx,dz=(gt[:,:2]-c.xy[1,k]).T
    w,_,l=o.dimensions;ow,_,ol=obs.dimensions;h=gt[:,2]
    C,D1=abs(np.cos(h-ang)),abs(np.sin(h-ang))
    def sep(a,l,w,ol,ow):
        return np.maximum(abs(dx*np.sin(a)+dz*np.cos(a))-(l+ol*C+ow*D1)/2,abs(dx*np.cos(a)-dz*np.sin(a))-(w+ow*C+ol*D1)/2)
    gap=np.maximum(sep(h,ol,ow,l,w),sep(ang,l,w,ol,ow))
    t=np.flatnonzero(gap<=0)[0]
    print('replay',i,t,gap[t],c.tab.loc[[0,k],['w','h','hit','new']])
    f,ax=layout(1,3,2.14,.03,.23)
    for j,a in enumerate(ax[0]):
        header(a,['(a) 决策起点','(b) 场景基准　组合机动','(c) PAIRF 重选　保持'][j])
        u=k if j==1 else 0
        path=c.xy[1,u];pos=path[t] if j else c.center;p=gt[t,:2] if j else obs.position
        center=(c.xy[1,[0,k],t].mean(0)+p)/2 if j else (np.array(p)+pos)/2
        mapview(a,c,center,9.1)
        if j:
            track(a,path[:t+1],ego);track(a,gt[:t+1,:2],cyan)
        edge=coral if j==1 else WHT
        actor(a,c,c.e,(-15,24 if pos[1]>p[1] else -24),edge=edge,pos=pos,yaw=c.yaw[1,u,t] if j else o.yaw)
        actor(a,c,i,(14,-24 if pos[1]>p[1] else 24),edge=edge,pos=p,yaw=h[t] if j else obs.yaw)
        note(a,.045,.932,('%.2f s　'%((t+1)/25)+('首次接触' if j==1 else '分离')) if j else '0 s　实测')
        scale(a,9.1,3)
    save(f,'switch')
if __name__=='__main__':reg();paired();replay()
