from draw10 import *
COL=[ego,'#a7cfff','#ff9967','#73f6e6']
LINK=['-','--',':','--']
NAME=['自车 E','前车 F','后车 R','横穿车 C']
def junction(u,x,L,R,h,y=0):
    u.set(xlim=(L,R),ylim=(y-h,y+h),xticks=[],yticks=[],aspect='equal')
    u.set_autoscale_on(False);u.spines[:].set_visible(False)
    u.set_facecolor('#d5dfd1')
    u.axhspan(-3.65,3.65,color='#4b5966')
    u.axvspan(x-1.825,x+1.825,color='#4b5966')
    for s in [-1,1]:
        u.plot([L,x-1.825,np.nan,x+1.825,R],[s*3.65]*5,c=WHT,lw=.65)
        u.plot([x+s*1.825]*5,[y-h,-3.65,np.nan,3.65,y+h],c=WHT,lw=.65)
def veh(u,q,t,o,off,sz=7.8,txt=None,bad=False):
    p=q[:t+1,o,:2];x,y=p[-1];L,R=u.get_xlim();D,H=u.get_ylim()
    col=COL[o]
    track(u,p,col,LINK[o],1.38,False)
    for v in range(0,t,25):
        u.scatter(*p[v],fc=col,s=10,lw=.5,ec=ink,zorder=10)
    if x<L-2.6 or x>R+2.6 or y<D-2.6 or y>H+2.6:return
    car(u,p[-1],q[t,o,4],1.85,4.6,col,kind=['gold','blue','white','green'][o],z=16-o*.2)
    u.add_patch(Polygon(corners(p[-1],q[t,o,4],1.85,4.6),ec='#ff7044' if bad else WHT,fc='none',lw=1.04 if bad else .62,zorder=17))
    if off and x>L+1 and x<R-1 and y>D+.5 and y<H-.5:leader(u,p[-1],txt or NAME[o],off,ego if o==0 else WHT,size=sz)
def label(u,x,y,t,align='left',size=8.2):
    u.text(x,y,t,ha=align,va='center',fontsize=size,color='#0f2e3d',transform=u.transAxes,zorder=25)
def story():
    d=np.load(P/'trace_cross_413.npz')
    f,ax=layout(3,1,3.94,.258,.025,space=.05)
    for j,u in enumerate(ax[:,0]):
        q=d['q'][j];g=d['g'][j]
        pos=u.get_position()
        h=38.5*pos.height*3.94/(pos.width*width)
        junction(u,q[0,3,0],-16,61,h)
        offsets=[{0:(-24,26),2:(-26,27),3:(25,27)},{0:(-23,14),2:(-28,26),3:(26,23)},{0:(-23,20),2:(-29,26),3:(30,19)}][j]
        for o in [2,3,0]:veh(u,q,125,o,offsets[o])
        label(u,.015,.868,['(a) 保持初始运动','(b) 只查自车　大幅转向','(c) 受限重选　制动并小幅转向'][j],size=8.8)
        label(u,.982,.118,'后车与横穿车首次接触' if j==1 else '最小投影间隙 %.2f m'%g[:,5].min(),'right',8.15)
        scale(u,38.5)
    keylines(f,[(NAME[i],COL[i],LINK[i]) for i in [0,2,3]],y=.126)
    save(f,'story10')
def side():
    f,ax=layout(1,2,1.98,.26,.21,gap=.033)
    for j,u in enumerate(ax[0]):
        d=np.load(P/('trace_'+['occluded','aware'][j]+'_61.npz'))
        q=d['q'][1];tt=121
        h=26.5*u.get_position().height*1.98/(u.get_position().width*width)
        junction(u,q[0,3,0],27,80,h)
        for o,off in [(2,(-24,25)),(3,(28,23)),(0,(-16,20))]:veh(u,q,tt,o,off,bad=(o in [2,3] and not j))
        header(u,['(a) 后车只跟驰','(b) 后车同时观察横穿车'][j])
        label(u,.97,.115,'R 与 C 首次接触' if not j else 'R 与 C 间隙 %.2f m'%d['g'][1,tt,5],'right',8.05)
        scale(u,26.5)
    keylines(f,[(NAME[i],COL[i],LINK[i]) for i in [0,2,3]],y=.126)
    save(f,'side10')
if __name__=='__main__':story();side()
