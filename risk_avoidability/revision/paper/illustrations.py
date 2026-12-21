"""Camera-ready scene illustrations, with coordinates in the native recording frame."""
from compare_plots import *
from method import architecture,corners
from replay import geometry
from experiments.solver.path_contact import draws
from matplotlib import patheffects
cyan='#42f6ff'
coral='#ff8159'
white='#ffffff'
mint='#9AF542'
def layout(rows,cols,H,bottom=.09,top=.23,gap=.032,space=.04):
    f,ax=plt.subplots(rows,cols,figsize=(width,H),squeeze=False)
    f.subplots_adjust(left=.004,right=.996,top=1-top/H,bottom=bottom/H,wspace=gap,hspace=space)
    return f,ax
def scene(a,c,center,hx):
    q=a.get_position();base(a,c,center,hx,q.width*width/(q.height*a.figure.get_figheight()))
def foot(f,t):
    f.text(.5,.095/f.get_figheight(),t,ha='center',va='center',fontsize=8.05)
def mark(a,s,p,yaw,color):
    car(a,p,yaw,s.dimensions[0],s.dimensions[2],color,z=13)
def rose(a,xy):
    a.scatter(*xy,s=64,facecolor='none',edgecolor='#ff5429',lw=1.75,zorder=18)
def lane(a,xmin,xmax,h):
    a.set(xlim=(xmin,xmax),ylim=(-h,h),xticks=[],yticks=[])
    a.set_facecolor('#C3CFBF')
    for sp in a.spines.values():sp.set_visible(False)
    a.axhspan(-.83*h,.83*h,fc='#576674')
    for d in (-1,1):
        a.axhline(.74*h*d,lw=.8,color=white)
        a.axhline(.55*h*d,lw=.73,ls=(0,(7,6)),color=white,alpha=.86)
    a.set_aspect('equal')
def tradeoff():
    f,ax=layout(2,1,1.62,bottom=.016,top=.016,space=.06)
    for j,a in enumerate(ax.flat):
        lane(a,-22,22,2.48)
        for u,col in zip([-11,3-5*j,11],[plum,ego,target]):
            car(a,(u,0),np.pi/2,1.94,4.36,col,edge='white')
        for x1,x2,v,t in [(-8.82,.82-5*j,[.01,.20][j],'后车'),(5.18-5*j,8.82,[.40,.02][j],'前车')]:
            a.annotate('',(x1,0),(x2,0),arrowprops=dict(arrowstyle='<->',lw=1,color=white,shrinkA=0,shrinkB=0))
            a.text(.5*(x1+x2),.38,f'{t} {v:.2f}',ha='center',color=white,fontsize=8.2)
        a.text(-21,0,['(a)  保持原速','(b)  自车制动'][j],fontsize=9.1,color=white,va='center')
        a.text(14,0,['场景 0.406','场景 0.216'][j],fontsize=9.1,color=white,va='center')
    save(f,'01_tradeoff')
def fan(a,c,i,allmodes=True):
    xy,cv,p=c.pred[i]
    obs=np.array([c.tr[i][f].position for f in range(c.f+5,c.f+76,5)])
    top=p[:-1].argmax();best=np.linalg.norm(xy-obs,axis=-1).mean(-1).argmin()
    for k in (list(range(8)) if allmodes else [top,best]):
        traj=xy[k]
        col=cyan if k==top else (coral if k==best else '#8FC9FF')
        if allmodes and k==top:
            for t in [4,9,14]:
                u,b,v=cv[k,t];e,R=np.linalg.eigh([[u,b],[b,v]])
                size=2*np.sqrt(e*(-2*np.log(.05)))
                a.add_patch(Ellipse(traj[t],*size,angle=np.degrees(np.arctan2(*R[::-1,0])),fc=cyan,ec=cyan,alpha=.21,lw=.7,zorder=3))
        track(a,np.vstack([c.cur[i].position,traj]),col,lw=1.55 if k in [top,best] else .55,tip=not allmodes or k in [top,best])
    track(a,np.vstack([c.cur[i].position,obs]),white,'--',1.25)
def coverage():
    c=data('inD')
    f,ax=layout(1,3,2.16,.27)
    a=ax[0,0];scene(a,c,[49.8,-40.1],7.9)
    fan(a,c,c.e,False);cars(a,c)
    header(a,'(a)  inD 车辆 335 的预测')
    tag(a,.04,.18,'青线 1 号     橙线 7 号',fs=7.65)
    for j,a in enumerate(ax[0,1:]):
        # Analytic teaching example with two candidate centre sequences.
        a.set(xlim=(-1,11),ylim=(-4.15,4.15),xticks=[],yticks=[],aspect='equal')
        a.set_facecolor('#566473')
        for sp in a.spines.values():sp.set_visible(False)
        for y in [-2.81,2.81]:a.axhline(y,lw=.93,color='white',alpha=.7,ls=(0,(8,4)))
        t=np.linspace(0,1,81);x=1.7+t*8.1
        y=.3*np.sin(t*np.pi)
        for dy,col in [(1.64*t**2,cyan),(-1.64*(1-t)**2,coral)]:
            a.plot(x,y+dy,color=col,lw=1.26)
            for k in range(0,81,20):
                a.add_patch(Ellipse([x[k],(y+dy)[k]],1.42,3.62 if j and col==cyan else 1.18,ec=col,fc=(*to_rgb(col),.2),lw=.84))
        a.plot(x,y,c=white,lw=.9,ls='--')
        a.scatter(x[::20],y[::20],fc=white,ec=ink,lw=.5,s=17,zorder=6)
        car(a,(.29,0),np.pi/2,1.07,2.1,ego)
        a.text(5,-3.49,['前段由青色覆盖，后段转为橙色','青色候选覆盖全部五个时刻'][j],ha='center',color=white,fontsize=7.75)
        header(a,['(b)  逐时覆盖示意','(c)  整轨覆盖示意'][j])
    foot(f,'白虚线为实际路径。示意图的白点代表同一组观测，椭圆表示各时刻的位置范围。')
    save(f,'03_coverage')
def contact():
    c=from_case('rounD',13,66,2453);i=65
    s,R=inputs([c.obj],[c.cur[i]],[c.pred[i]])
    s=s[0,[0,6]].astype(float)
    u,v=draws(256).T
    x=s[...,0,None]+u*s[...,2,None]+v*s[...,3,None]
    y=s[...,1,None]+u*s[...,15,None]+v*s[...,6,None]
    gaps=np.maximum.reduce([abs(x)-s[...,7,None],abs(y)-s[...,8,None],abs(x*s[...,5,None]+y*s[...,4,None])-s[...,9,None],abs(x*s[...,4,None]-y*s[...,5,None])-s[...,10,None]])
    hits=gaps.min(2)<=0
    pos,angle=geometry([c.obj],np.arange(1,76)/25)
    paths=pos[0,1,[0,3]]
    cases=[]
    for j in (0,1):
        valid=hits[j]&~hits[1-j]
        weight=(valid*s[0,:,0,11,None]).sum()/256
        assert abs(weight-[.670,.127][j])<.001
        # Use a high weight mode, then the draw nearest its conditional median clearance.
        k=np.argmax(s[0,:,0,11]*valid.sum(1))
        js=np.where(valid[k])[0];margin=gaps[1-j,k].min(0)[js]
        n=js[np.argmin(abs(margin-np.median(margin)))]
        t=np.flatnonzero(gaps[j,k,:,n]<=0)[0]
        p=np.c_[x[0,k,:,n],y[0,k,:,n]]@R[0].T+paths[0]
        np.testing.assert_allclose(p,np.c_[x[1,k,:,n],y[1,k,:,n]]@R[0].T+paths[1],atol=2e-5)
        cases.append((p,t,angle[0]+np.arctan2(s[0,k,t,4],s[0,k,t,5])))
        print('paired path',j,k,n,t,weight,paths[:,t],p[t])
    f,ax=layout(1,4,1.88,.245,.23)
    for col,a in enumerate(ax[0]):
        j,b=divmod(col,2);p,t,yaw=cases[j]
        loc=paths[b,t];center=(paths[:,t].mean(0)+p[t])*.5
        scene(a,c,center,10.5)
        track(a,paths[b,:t+1],ego);track(a,p[:t+1],cyan)
        mark(a,c.obj,loc,angle[0],ego);mark(a,c.cur[i],p[t],yaw,target)
        for o,xy,theta in [(c.obj,loc,angle[0]),(c.cur[i],p[t],yaw)]:
            a.add_patch(Polygon(corners(xy,theta,o.dimensions[0],o.dimensions[2]),ec=coral if j==b else white,fill=False,lw=.85,zorder=17))
        tag(a,.035,.969,f'{(t+1)/25:.2f} s   '+('接触' if j==b else '分离'))
        header(a,['(a)  样本甲 · 保持','(b)  甲 · 制动','(c)  样本乙 · 保持','(d)  乙 · 制动'][col])
    foot(f,'甲的接触被消除                              乙的接触由制动引入')
    save(f,'04_contact')
def switch(trace=False):
    c=data('switch');pos,yaw=geometry([c.obj],np.arange(1,76)/25)
    f,ax=layout(1,4,2.13 if trace else 1.92,.255,.236)
    for k,a in enumerate(ax[0]):
        b=3 if trace else k
        t=[0,40,58,65][k] if trace else 75
        scene(a,c,[68.6,-60.3] if trace else [74,-65.8],17.25 if trace else 11.95)
        xy=np.vstack([c.center,pos[0,0,b,:t]])
        if len(xy)>1:track(a,xy,ego,lw=1.45)
        mark(a,c.obj,xy[-1],yaw[0],ego)
        for i in [76,80]:
            if trace:
                series=np.array([c.tr[i][z].position for z in range(c.f,c.f+t+1)])
                p=c.tr[i][c.f+t]
                if t:track(a,series,cyan,lw=1.4)
                mark(a,c.cur[i],series[-1],p.yaw,target if i==76 else aux)
            else:
                points,_,prob=c.pred[i]
                path=points[prob[:-1].argmax()]
                if i==76:track(a,path,cyan)
                s,_=inputs([c.obj],[c.cur[i]],[c.pred[i]])
                pose=s[0,0,prob[:-1].argmax(),-1]
                mark(a,c.cur[i],path[-1],yaw[0]+np.arctan2(pose[4],pose[5]),target if i==76 else aux)
        if trace:
            if k==3:rose(a,.5*(xy[-1]+np.array(c.tr[76][c.f+t].position)))
            header(a,f'({chr(97+k)})  {t/25:.2f} s')
        else:
            risk=np.array(c.row['pair'])
            w=(1-(1-risk[:,k]).prod(-1)).max()
            tag(a,.03,.972,f'场景 {w:.3f}')
            header(a,f'({chr(97+k)})  '+('保持' if not k else f'制动 {2*k} m/s²'))
    foot(f,'黄色为自车 77，绿色为后车 76，白色为静止车 80。'+('红圈标出首次车体接触。' if trace else '邻车取权重最高的预测终点。'))
    save(f,'08_trace' if trace else '05_decision')
def evidence():
    f,ax=layout(1,3,2.08,.26,.23)
    for a,(key,i,h,center) in zip(ax[0],[('inD',336,17,[62,-29]),('rounD',90,18,[85,-59]),('exiD',442,41,[384,-191])]):
        c=data(key);scene(a,c,center,h)
        fan(a,c,i);mark(a,c.cur[i],c.cur[i].position,c.cur[i].yaw,ego)
        header(a,f'{key}   {c.rid}/{c.f}   车辆 {i}')
        bar(a,h)
    foot(f,'实测轨迹用白虚线，青线为最高权重候选，橙线为事后误差最小的候选，浅蓝线为其余候选。')
    save(f,'06_evidence')
if __name__=='__main__':
    tradeoff();architecture();coverage();contact();switch();switch(True);evidence()
