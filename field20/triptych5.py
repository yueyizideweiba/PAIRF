"""Three matched rollouts, no truncation before the shared observation time."""
from plates5 import *
from transfer5 import hold_trace,sim,get,root
def trace():
    k='cross';i=413
    base=sim.sample(k,1024,966272).iloc[[i]]
    run=hold_trace()
    states=[];gaps=[];log={}
    for pol in ['hold','node','guard']:
        q,z=run(k,base,pol,save=True)
        q=q[0]
        g=sim.contacts(q)
        assert len(q)==126 and g[:-1].min()>0
        if pol!='hold':
            ref=get('primary',k,pol).iloc[i]
            assert ref.stop==125 and ref.RC==(g[-1,5]<=0) and ref.hit==(g.min()<=0)
        states.append(q);gaps.append(g);log[pol]=z
        print(pol,q[-1,[0,2,3],:2].round(3),g[:,5].min())
    np.testing.assert_equal(np.array(states)[:,0],np.repeat(states[0][0][None],3,axis=0))
    assert (np.min(gaps,axis=(1,2))<=0).tolist()==[False,True,False]
    np.savez(root/'triple5_cross_413.npz',states=states,gaps=gaps,**log)
def draw():
    d=np.load(root/'triple5_cross_413.npz')
    f,ax=layout(3,1,4.27,.253,.015,space=.044)
    titles=['(a) 全程保持','(b) 只评价直接车对　大幅转向','(c) 核查邻车对　制动并小幅转向']
    for j,u in enumerate(ax[:,0]):
        q=d['states'][j]
        pos=u.get_position()
        hw=38.5;hy=hw*pos.height*4.27/(pos.width*width)
        u.set(xlim=(-16,61),ylim=(-hy,hy),xticks=[],yticks=[])
        u.set_aspect('equal');u.set_autoscale_on(False)
        u.set_facecolor('#c7d3c1');u.spines[:].set_visible(False)
        u.axhspan(-3.65,3.65,color='#515e6a')
        x=q[0,3,0]
        u.axvspan(x-1.825,x+1.825,color='#515e6a')
        for sign in [-1,1]:
            u.plot([-16,x-1.825,np.nan,x+1.825,61],[sign*3.65]*5,c=WHT,lw=.75)
            u.plot([x+sign*1.825]*5,[-hy,-3.65,np.nan,3.65,hy],c=WHT,lw=.75)
        for o,col,ls in [(2,'#ff9263',':'),(0,ego,'-'),(3,cyan,'--')]:
            p=q[:,o,:2];track(u,p,col,ls,1.48,False)
            for v in range(0,125,25):
                xx,yy=p[v]
                if -15<xx<60 and abs(yy)<hy-.5:
                    u.scatter(xx,yy,fc=col,s=11,lw=.55,ec=ink,zorder=12)
            edge=('#ff7750' if j==1 and o in [2,3] else WHT)
            car(u,p[-1],q[-1,o,4],1.85,4.6,col,kind={0:'gold',2:'white',3:'green'}[o],z=15)
            u.add_patch(Polygon(corners(p[-1],q[-1,o,4],1.85,4.6),ec=edge,fc='none',lw=.81,zorder=17))
            off=[{0:(-20,31),2:(-28,30),3:(33,31)},{0:(-22,17),2:(-30,31),3:(34,26)},{0:(-19,25),2:(-35,-31),3:(33,21)}][j][o]
            leader(u,p[-1],{0:'自车 E',2:'后车 R',3:'横穿车 C'}[o],off, size=8.1)
        u.text(.016,.84,titles[j],transform=u.transAxes,fontsize=9.35,color='#122d37')
        u.text(.984,.09,['R 与 C 分离　间隙 2.40 m','R 与 C 首次接触','R 与 C 分离　间隙 12.55 m'][j],ha='right',transform=u.transAxes,fontsize=8.45,color='#122d37')
        scale(u,hw,5)
    keylines(f,[('自车 E',ego,'-'),('后车 R','#ff9263',':'),('横穿车 C',cyan,'--')],y=.123)
    save(f,'response5')
if __name__=='__main__':
    trace()
    draw()
