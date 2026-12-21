from diagrams import *
def minkowski():
    f,ax=layout(1,3,1.94,.21,.25,.095)
    for j,a in enumerate(ax[0]):
        a.set(xlim=(-7.9,7.9),ylim=(-5.54,5.54),xticks=[],yticks=[],aspect='equal')
        for b in a.spines.values():b.set_visible(False)
        header(a,['(a) 双车相对姿态','(b) 邻车中心接触域','(c) 相关高斯与积分边界'][j])
        if j==0:
            a.set_facecolor('#dbe3e8')
            a.plot([-9,9],[-.45]*2,color='white',lw=1.7,ls='--')
            a.plot([-5,3],[-2,1.5],c=ink,ls=':',lw=1)
            for p,y,c in [((-4,-2),np.pi/2,ego),((3,1.5),2.34,target)]:
                car(a,p,y,1.9,4.6,c)
                a.add_patch(Polygon(corners(p,y,1.9,4.6),fc='none',ec=ink,lw=.7,zorder=15))
                a.scatter(*p,s=9,color=ink,zorder=16)
        else:
            l=corners((0,0),np.pi/2,1.9,4.6)
            k=corners((0,0),2.34,1.9,4.6)
            z=(l[:,None]-k).reshape(-1,2);w,h=np.max(z,0)
            a.add_patch(Rectangle((-w,-h),2*w,2*h,fc='#f4c68b',ec='#945825',lw=.9,ls='--'))
            a.add_patch(Polygon(z[ConvexHull(z).vertices],ec=teal,fc='#a9daca',lw=1.1))
            if j==1:
                car(a,(0,0),np.pi/2,1.9,4.6,ego)
                for p in ([w,0],[w-.15,h-.2]):
                    a.scatter(*p,color=ink,s=13)
                txt(a,-.2,4.75,'外接域多计四角',red)
                ar(a,[(2.9,4.6),(w-.13,h+.25)],red)
            else:
                u=np.linspace(-8,8,201);x,y=np.meshgrid(u,u)
                X=(x-3)/2;Y=(y-1.5)/1.3
                q=(X**2-1.4*X*Y+Y**2)/.51
                a.contour(x,y,q,[.8,2.1,4,6.2,8.6],colors='#284789',linewidths=.86)
                a.vlines(2,-h,h,color=red,lw=1.25)
                txt(a,-2.,-4.57,'固定纵向位置',red,8)
    foot(f,'黄色为自车，绿色为邻车或其中心接触域。虚线矩形为积分区域，蓝线为等密度线。')
    save(f,'minkowski')
def geometry():
    # Analytically evaluate a conditional miss branch anchored on a real state.
    from experiments.solver.analytic_contact import _joint_rect_prob,minkowski_half_extents
    c=example(0);o=c.cur[c.p]
    f,ax=layout(1,3,2.15,.32,.22)
    t=2.;ang=np.arctan2(*c.obj.velocity);a0,b0=minkowski_half_extents(c.obj.dimensions,o.dimensions,o.yaw-ang)
    u=np.array([np.sin(ang),np.cos(ang)]);v=u[::-1]*[1,-1]
    z0=c.center;vo=np.array(o.velocity);end=np.array(o.position)+t*vo
    org=(z0+np.array(o.position)+end)/3;print('xy',z0,o.position,end);x,z,g=mesh(org,24,.20)
    d=m.longitudinal(np.array([np.linalg.norm(c.obj.velocity)]),np.array([2.]))[0,0,:,0]
    for j,a in enumerate(ax[0]):
        scene(a,c,org,24);header(a,['(a) 冻结自车','(b) 匀速保持','(c) 直线制动 4 m/s²'][j])
        r=end-(g+[0,d[0],d[2]][j]*u);vec=np.ones(len(g))
        pr=_joint_rect_prob(vec*a0,vec*b0,r@u,r@v,vec*4,vec*4,vec*0)
        err=end-z0-[0,d[0],d[2]][j]*u
        test=_joint_rect_prob(np.array([a0]),np.array([b0]),np.array([err@u]),np.array([err@v]),np.array([4.]),np.array([4.]),np.array([0.]))
        print(c.e,c.p,j,'observed start',test,'peak',pr.max())
        paint(a,x,z,pr.reshape(len(z),len(x)),.4)
        track(a,[o.position,end],mint,'--')
        track(a,[z0,z0+[0,d[0],d[2]][j]*u],ego)
        cars(a,c);bar(a,24)
    colors(f,.345,.4,.31)
    save(f,'branch')
if __name__=='__main__':
    minkowski()
    geometry()
