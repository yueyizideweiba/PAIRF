"""Draw paired geometry directly in world metres.
Run from risk_avoidability, with V and revision/paper on PYTHONPATH.
Inputs are the original rounD file, Waymo vector data and two simulator logs.
With --verify, also audit the matched trajectory database and the chosen action.
"""
from pathlib import Path
from types import SimpleNamespace
import gzip,json,os
import numpy as np
import pandas as pd
from shapely.geometry import LineString,box
from shapely.ops import unary_union,polygonize
from art import (mpl,plt,pe,car,ego,aux,target,width,ink,Line2D,Polygon,BG)
import maneuver as m
from egomap18 import data, gap18
D=Path(__file__).resolve().parent/'figures'
yellow='#ffcb38'
ice='#73e9fc'
warm='#b54819'
cool='#066997'
white='#fafbfd'
dash=(0,(4,2.1))
halo=[pe.withStroke(linewidth=1.9,foreground='#132330')]
def save(f,name):
    for ext in ('svg','pdf','png'):
        f.savefig(D/(name+'21fig.'+ext),dpi=360)
    plt.close(f)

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
def curveaxes(a,xl,yl,xs,ys,lab):
    a.set(xlim=xl,ylim=yl,xticks=xs,yticks=ys)
    a.spines[['top','right']].set_visible(False)
    a.tick_params(labelsize=8.1,length=2,pad=2)
    a.set_ylabel(lab,fontsize=8.4,labelpad=1)
    a.grid(axis='y',lw=.48,color='#ccd9e0')

def verify_actions(raw):
    """Check assignment to the ablation arms, and why actor 681 appears in panel B."""
    import pickle
    from experiments.solver.path_contact import quadrature
    t=D.parent/'study'
    key='e==680 and f==26226'
    sel=pd.read_csv(t/'x17/locked_actions.csv.gz').query('ds=="rounD" and r==21 and '+key)
    assert len(sel)==1 and sel[['base','chosen','state']].values.tolist()==[[10,18,2]]
    _,_,sets,_=pickle.loads((t/'v3/rounD_21.pkl').read_bytes())
    parts=[u for u in sets[1] if u[0]==680 and u[1]['frame']==26226][0][2]
    ids=[u[1].track_id for u in parts]
    np.testing.assert_allclose(parts[0][0].position,raw[680][0],atol=.00001)
    for i in [678,681]:
        np.testing.assert_allclose(parts[ids.index(i)][3][:,:2],raw[i][1:],atol=.00001)
    q,_=m.transformed(parts,m.poses([parts[0][0]]),np.zeros(len(parts),int))
    expected=pd.read_csv(t/'v3/rounD_21.actions.gz').query(key).set_index('action')
    for col,delta in [('h',0),('hp',.30)]:
        q[...,7:11]+=delta
        q[...,12:15]+=delta
        h=quadrature(q,[[0.,0.]],256,transitions=True)[1][...,0].reshape(-1,2,20)
        for action in [10,18]:
            z=h[:,:,action]
            i,d=np.unravel_index(z.argmax(),z.shape)
            assert ids[i]==681 and d==0 and abs(expected.loc[action,col]-z[i,d])<1.e-7
            print('Max H:',action,'threshold',delta,'actor',ids[i],'delay',.7,'weight',z[i,d])
    
def detail():
    root=Path('highD_inD_exiD_rounD/rounD-dataset/data')
    f0=26226
    raw=pd.read_csv(root/'21_tracks.csv')
    meta=pd.read_csv(root/'21_recordingMeta.csv').iloc[0]
    bg,ext=BG.load('rounD',21,str(root))
    assert meta.frameRate==25 and np.isclose(ext[1]/bg.shape[1],meta.orthoPxToMeter*10)
    ids=(678,680,681)
    z={i:raw[(raw.trackId==i)&raw.frame.between(f0,f0+75)].sort_values('frame') for i in ids}
    assert all(np.array_equal(q.frame,np.arange(f0,f0+76)) for q in z.values())
    pos={i:q[['xCenter','yCenter']].values for i,q in z.items()}
    theta={i:np.deg2rad(q.heading.values) for i,q in z.items()}
    dims={i:(q.length.iloc[0],q.width.iloc[0]) for i,q in z.items()}
    import sys
    if '--verify' in sys.argv: verify_actions(pos)
    orig=pos[680][0]
    v=z[680][['xVelocity','yVelocity']].values[0]
    obj=SimpleNamespace(velocity=v,position=orig,yaw=np.pi/2-theta[680][0])
    ids2=[10,18]
    np.testing.assert_allclose(m.B[ids2],[4,4]);np.testing.assert_allclose(m.L[ids2],[-1.8,-3.5])
    xy,yaw=[q[0,0,ids2] for q in m.poses([obj])[:2]]
    heading=np.pi/2-yaw
    forward=v/np.linalg.norm(v)
    lateral=np.array([-forward[1],forward[0]])
    dlat=(xy-orig)@lateral
    time=np.arange(76)*.04
    def gap(xy,heading,u):
        steps=[]
        for n,(p,q) in enumerate(zip(xy,heading),1):
            steps.append(gap18(np.r_[p,0,0,q,dims[680]],np.r_[pos[u][n],0,0,theta[u][n],dims[u]]))
        return np.array(steps)
    g=np.array([gap(x,y,681) for x,y in zip(xy,heading)])
    np.testing.assert_allclose(g[:,-1],[.57020,.755212],atol=1e-5)
    np.testing.assert_allclose(dlat[:,-1],[.60744088,1.17279690],atol=1e-5)
    assert np.all(g.argmin(axis=1)==74)
    print('rounD 21/26226', 'lateral', dlat[:,-1], 'centre distance', np.linalg.norm(xy[0,-1]-xy[1,-1]),
          'heading change',np.rad2deg(heading[:,-1]-heading[:,0]),'gap',g[:,-1])
    f=plt.figure(figsize=(width,2.40))
    a=axes(f,.003,.121,.313,.764)
    b=axes(f,.325,.121,.305,.764)
    u=axes(f,.707,.244,.274,.616)
    for ax,titletext in zip((a,b,u),['(a) 环岛入口   0 s','(b) 同一时刻的车身轮廓   3 s','(c) 自车相对初始方向的横移']):
        title(f,ax.get_position().x0+ax.get_position().width/2,.945,titletext)
    for ax,ctr,h in [(a,(89.3,-64.1),14.05),(b,(99.44,-55.50),4.93)]:
        geometry(ax,ctr,h)
        ax.imshow(bg,extent=ext,origin='upper',interpolation='bilinear',aspect='equal',zorder=0)
    for i in (681,678):
        line(a,pos[i],white,dash,1.28)
    for path,co,ls in zip(xy,[yellow,ice],[dash,'-']):
        line(a,np.vstack([orig,path]),co,ls,1.19)
    for i,off in zip(ids,[(16,10),(-22,10),(18,-9)]):
        car(a,pos[i][0],np.pi/2-theta[i][0],*dims[i][::-1],ego if i==680 else target,z=10)
        label(a,pos[i][0],('自车 ' if i==680 else '')+str(i),off,yellow if i==680 else white)
    bar(a,5,.64)
    line(b,pos[681],white,dash,1.2)
    rear=pos[681][-1];phi=theta[681][-1]
    car(b,rear,np.pi/2-phi,*dims[681][::-1],target,z=11)
    line(b,outline(rear,phi,*dims[681]),white,'-',.78,12)
    label(b,rear,'681',(-23,15))
    for j,(path,co,ls) in enumerate(zip(xy,[yellow,ice],[dash,'-'])):
        line(b,path,co,ls,1.17)
        perimeter=outline(path[-1],heading[j,-1],*dims[680])
        b.add_patch(Polygon(perimeter,ec='none',fc=co,alpha=.13,zorder=9))
        line(b,perimeter,co,ls,1.38,13)
        b.scatter(*path[-1],s=18,zorder=14,c=co,ec=ink,lw=.6,marker=['s','o'][j])
    label(b,xy[1,-1],'自车 680',(-33,8))
    bar(b,2,.64)
    curveaxes(u,(-.035,3.12),(-.035,1.43),[0,1,2,3],[0,.4,.8,1.2],'横向位移 / m')
    u.set_xlabel('时距 / s',fontsize=8.35,labelpad=1.8)
    u.axvline(.7,lw=.72,color='#90a2af',ls=':')
    u.text(.7,1.27,'转向指令生效',va='center',ha='center',size=8.0)
    u.fill_between(time[1:],*dlat,color='#dfebf0')
    for j,(val,co,ls) in enumerate(zip(dlat,[warm,cool],[dash,'-'])):
        u.plot(time,np.r_[0,val],c=co,lw=1.48,ls=ls,marker=["s","o"][j],ms=3.45,markeredgewidth=.38,mec=white,markevery=[30,40,50,60,70])
        u.scatter(3,val[-1],s=21,ec=white,lw=.6,c=co,zorder=8,marker=['s','o'][j])
        u.annotate('%.2f'%val[-1],(3,val[-1]),xytext=(-1,5 if j else -13),textcoords='offset points',
                   color=co,ha='right',fontsize=8.85)
    keys=[]
    for name,c,ls,mark in [('小幅转向',yellow,dash,'s'),('大幅转向',ice,'-','o'),('邻车实测',white,dash,None)]:
        keys.append(Line2D([0,1],[0,0],color=c,ls=ls,lw=1.37,marker=mark,ms=4,markeredgewidth=.55,
                       markeredgecolor=ink,path_effects=[pe.withStroke(linewidth=2.45,foreground=ink)],label=name))
    f.legend(handles=keys,loc='center',bbox_to_anchor=(.32,.055),ncol=3,handlelength=2.05,handletextpad=.44,
             columnspacing=1.10,fontsize=8.13,borderpad=0)
    save(f,'detail')

def road_layer(a,raw,off):
    """Separate faces only where original road edges and the viewport enclose them.
    No inferred vehicle position, satellite texture or hand-drawn road geometry."""
    x0,x1=a.get_xlim();y0,y1=a.get_ylim()
    bb=box(x0,y0,x1,y1)
    edges=[bb.boundary];lanes=[];features=[]
    for r in raw['roads']:
        xyz=np.array([[p['x'],p['y'],p.get('z',-34.)] for p in r['geometry']])
        if len(xyz)<2 or abs(np.median(xyz[:,2])+34)>3:continue
        p=xyz[:,:2]-off
        l=LineString(p).intersection(bb)
        if l.is_empty: continue
        if r['type']=='lane':lanes.append(l)
        if r['type']=='road_edge':edges.append(l)
        features.append((r['id'],r['type'],r['map_element_id'],p))
    a.set_facecolor('#556371')
    for s in polygonize(unary_union(edges)):
        if s.intersection(unary_union(lanes)).length<.01:
            a.add_patch(Polygon(np.asarray(s.exterior.coords),fc='#adc3ae',ec='none',zorder=.04))
    for i,kind,q,p in features:
        if kind=='lane':
            a.plot(*p.T,c='#97a8b8',lw=.45,alpha=.39,zorder=.4)
        elif kind=='road_line':
            assert q in (7,11)
            a.plot(*p.T,c=white if q==7 else '#ffe497',lw=.88,zorder=1.4)
        elif kind=='road_edge':
            a.plot(*p.T,c='#e4e9e0',lw=1.27,zorder=1,solid_joinstyle='round',
                   path_effects=[pe.withStroke(linewidth=2.15,foreground='#39494d')])
        elif kind=='crosswalk':
            assert q==18 and len(p)==4
            d=np.argmax(np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1))
            p=np.roll(p,-d,axis=0)
            n=round(np.linalg.norm(p[0]-p[1])/.95)
            for j in range(n):
                t=np.array([(j+.15)/n,(j+.68)/n])[:,None]
                stripe=np.vstack([p[0]+t*(p[1]-p[0]),p[3]+t[::-1]*(p[2]-p[3])])
                a.add_patch(Polygon(stripe,fc='#e8eff4',ec='none',alpha=.77,zorder=1.1))
            if i==407:
                center=p.mean(axis=0)
        elif kind=='speed_bump':
            assert q==19
            a.add_patch(Polygon(p,fc='#e7d598',ec='#d8c892',alpha=.62,lw=.42,zorder=1.2))
    return center

def public():
    v,r,off,k,g=data()
    raw=json.load(gzip.open(Path(os.environ['U'])/'raw/6643.json.gz'))
    assert raw['scenario_id']=='fbe0acda68cb076b'
    actors=[k,1,31,129]
    for i in actors:
        p=raw['objects'][i]['position'][0]
        assert v[0,i,8]==raw['objects'][i]['id'] and np.linalg.norm(v[0,i,:2]+off-[p['x'],p['y']])<.01
    assert not any(z[:26,actors,-1].any() for z in (v,r))
    mins=g[:,:26].argmin(axis=1)
    assert np.array_equal(mins,[25,24])
    print(raw['scenario_id'],'minima at',mins*.1,'gap',g[np.arange(2),mins])
    f=plt.figure(figsize=(width,2.73))
    for j,t in enumerate([3,24]):
        a=axes(f,.003+.331*j,.02,.320,.872)
        geometry(a,(17.7,15.8),21.2)
        center=road_layer(a,raw,off)
        title(f,.163+.331*j,.945,['(a) 首次改选   0.3 s','(b) 交会时刻   2.4 s'][j])
        for i,offid in zip(actors,[[(26,10),(-20,12),(-16,-13),(8,12)],[(25,-13),(-23,6),(-22,9),(15,11)]][j]):
            xx,yy,_,_,theta,L,w,z,obj,typ,rm=v[t,i]
            assert not rm
            col=ego if i==k else target if i==31 else aux
            if j:
                line(a,v[3:t+1,i,:2],col if i!=129 else '#ea765d','-' if i==k else dash,1.31)
            if typ==1:
                car(a,[xx,yy],np.pi/2-theta,w,L,col,z=13)
            else:
                a.scatter(xx,yy,c='#ea765d',marker='o',s=14,ec='white',lw=.65,zorder=16)
            label(a,(xx,yy),('自车 ' if i==k else '行人 ' if i==129 else '')+str(int(obj)),offid,
                  yellow if i==k else white)
        if j==0:
            label(a,center+[-2,-1.25],'人行横道',(-36,4))
            label(a,(13.24,7.97),'减速带',(-26,-8))
        bar(a,5,.73)
    u=axes(f,.741,.203,.241,.667)
    title(f,.846,.945,'(c) 自车与 576 的投影间隙')
    curveaxes(u,(2.065,2.54),(.51,4.85),[2.1,2.2,2.3,2.4,2.5],[1,2,3,4],'投影间隙 / m')
    u.set_xlabel('时间 / s',fontsize=8.4,labelpad=2)
    u.plot([2.4,2.4],[.51,3.66],ls=':',color='#9bacba',lw=.7)
    for y,c,ls,tag,marker,idx in zip(g,[cool,warm],['-',dash],['计入 P','去除 P'],['o','s'],mins):
        x=np.arange(21,26)*.1
        u.plot(x,y[21:26],ls=ls,lw=1.43,c=c,marker=marker,ms=4.6,mec='white',mew=.48,label=tag)
        u.annotate('%.2f'%y[idx],(idx*.1,y[idx]),xytext=(-4 if idx==25 else -7,9 if idx==25 else -13),
                   ha='center',textcoords='offset points',color=c,fontsize=8.67)
    u.legend(loc='upper right',fontsize=8.17,frameon=False,borderpad=.12,handlelength=1.95)
    save(f,'public')

if __name__=='__main__':
    detail()
    public()
