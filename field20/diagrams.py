"""Regenerate plates from trajectory data and the same instantaneous vehicle frames as the solver."""
from field_scenes import *
from method import box,frame,ar,txt,stack
import maneuver as m
from experiments.solver.path_contact import ref
import sys
def save(f,label):
    for suf in ['png','pdf','svg']:f.savefig(m.out.parent/'figures'/f'{label}.{suf}',dpi=320)
    plt.close(f)
@lru_cache(12)
def case(ds,r,e,t):
    c=from_case(ds,r,e,t)
    tab=m.recorded(ds,r)
    c.tab=tab.query('e==@e and f==@t').reset_index(drop=True)
    c.pose=m.poses([c.obj]);c.xy,c.yaw=[v[0] for v in c.pose[:2]]
    items=[(c.obj,c.cur[i],c.pred[i],np.array([[*u.position,u.yaw] for j,u in list(c.tr[i].items())[1:]]),0) for i in c.ids]
    c.data,c.margin=m.transformed(items,c.pose,np.zeros(len(items),int))
    c.margin=c.margin.reshape(-1,2,20)
    return c
R=('rounD',16,37,2409)
T=('rounD',21,556,21269)
X=('inD',15,97,6736)
Y=('exiD',20,450,7608)
def mapfield(c,k,delay):
    # A hypothetical origin translates the whole ego trajectory in world
    # coordinates. Project every offset anew after the ego has turned.
    h=13.;x,z,g=mesh(c.center,h,.25)
    vals=[]
    samp=c.data[:,[0,20*delay+k]]
    angle=c.yaw[[0,delay],[0,k]]
    A=np.stack([np.sin(angle),np.cos(angle)],-1)
    for start in range(0,len(g),128):
        off=g[start:start+128]-c.center
        s=np.broadcast_to(samp,(len(off),*samp.shape)).copy()
        s[...,0]-=(off@A.transpose(0,2,1)).transpose(1,0,2)[:,None,:,None,:]
        s[...,1]-=(off@(A[...,::-1]*[1,-1]).transpose(0,2,1)).transpose(1,0,2)[:,None,:,None,:]
        q=s.reshape(-1,*s.shape[2:])
        h1,ex=query(q,n=32)
        h2,v=m.quadrature(q,[[0.,0.]],32,transitions=True)
        np.testing.assert_allclose(h1,h2,atol=1.e-5)
        vals.append(np.c_[ex.reshape(len(off),-1,2).max(1),v[:,1].reshape(len(off),-1).max(1)])
    return x,z,np.concatenate(vals).T.reshape(3,len(z),len(x))
def field():
    f,ax=layout(2,3,3.75,.39,.24)
    for j,(key,k) in enumerate([(R,19),(T,17)]):
        c=case(*key)
        c.p=c.ids[c.margin[:,0,k].argmin()]
        x,z,v=mapfield(c,k,0)
        print('field',key,c.p,v[:,52,52],v.max((1,2)),flush=True)
        for l,a in enumerate(ax[j]):
            scene(a,c,c.center,13.)
            if not j:header(a,['(a) 保持的连续暴露','(b) 暴露差（组合减保持）','(c) 单车最大新增质量'][l])
            if l==1:
                cm=LinearSegmentedColormap.from_list('delta',['#00d9ff','#2b87eb','#587daa','#f9b865','#ff582b'])
                w=v[1]-v[0]
                a.imshow(w,extent=(x[0]-.125,x[-1]+.125,z[0]-.125,z[-1]+.125),origin='lower',interpolation='bilinear',
                      alpha=.9*(1-np.exp(-abs(w)/.025)),cmap=cm,vmin=-.4,vmax=.4,aspect='equal',zorder=2)
                if j:
                    u=a.get_position()
                    cb=f.colorbar(mpl.cm.ScalarMappable(cmap=cm,norm=Normalize(-.4,.4)),cax=f.add_axes([u.x0+.021,.043,u.width-.042,.017]),orientation='horizontal',ticks=[-.4,0,.4],extend='both')
                    cb.outline.set_visible(False);cb.ax.tick_params(labelsize=7.5,pad=.8)
                    print('delta',w.min(),w.max())
            else:paint(a,x,z,v[l])
            cars(a,c);bar(a,13)
            if j and l!=1:colors(f,a.get_position().x0+.021,1,a.get_position().width-.042)
    save(f,'fields')
def outline(a,s,p,y,col):
    a.add_patch(Polygon(corners(p,y,s.dimensions[0],s.dimensions[2]),fc='none',ec=col,lw=.75,zorder=17))
def replay(c,actions,file,names,delay=None):
    f,ax=layout(1,len(actions),1.98,.045,.235)
    if delay is None:delay=c.margin[:,:,actions[-1]].min(0).argmin()
    t=c.margin[:,delay,actions[-1]].argmin()
    i=c.ids[t];c.p=i
    other=c.tr[i]
    pts=np.array([u.position for u in other.values()])
    # Closest axes for the last maneuver. All panels show the same instant.
    s=pts[1:]-c.xy[delay,actions[-1]]
    t=np.linalg.norm(s,axis=-1).argmin()+1
    now=other[c.f+t].position
    ends=c.xy[delay,actions,t-1]
    z=np.vstack([ends,now])
    mid=(z.min(0)+z.max(0))/2;h=max(8,np.ptp(z,axis=0).max()*.83+4.5)
    print(file,i,delay,t/25,'margin',c.margin[:,delay,actions].min(0),'vals',c.tab.loc[actions,['w','h']].values.tolist(),flush=True)
    for a,k,name in zip(ax[0],actions,names):
        scene(a,c,mid,h);header(a,name)
        for b in c.ids:
            st=c.tr[b][c.f+t]
            mark(a,c.cur[b],st.position,st.yaw,target if b==i else aux)
            if b==i:
                track(a,pts[:t+1],mint,'--',1.18,False);outline(a,c.cur[b],st.position,st.yaw,mint)
        p=c.xy[delay,k,t-1];ang=c.yaw[delay,k,t-1]
        track(a,np.vstack([c.center,c.xy[delay,k,:t]]),ego,'-',1.35,False)
        mark(a,c.obj,p,ang,ego);outline(a,c.obj,p,ang,ego)
        tag(a,.037,.946,'W = %.3f'%c.tab.w[k])
        bar(a,h,3)
    save(f,file)
def timeline():
    f,ax=layout(1,4,1.88,.04,.24)
    for i,t in enumerate([6732,6736,6738,6740]):
        c=case(*X[:3],t)
        z=c.tab
        wc,we,ph,k=[u[0] for u in m.classify(z.w.values[None],z.road.values[None])]
        a=ax[0,i];scene(a,c,(c.center+c.xy[0,0,-1])*0.5,17)
        header(a,'%d 帧　'%t+['预警','预警','危险','集内失效'][i])
        c.p=c.ids[c.margin[:,:,k].min(1).argmin()]
        for b in (0,k):
            track(a,np.vstack([c.center,c.xy[0,b]]),cyan if b==0 else ego,'--' if not b else '-')
        path(a,c,c.p,gt=True);cars(a,c);bar(a,17,3)
        tag(a,.023,.963,'%.3f / %.3f'%(wc,we))
    save(f,'timing')
def motion():
    f,ax=layout(1,3,1.95,.03,.23)
    c=case(*R);s=c.obj
    p=c.xy[0];z=np.vstack([p.reshape(-1,2),c.center])
    center=(z.max(0)+z.min(0))/2
    h=max(10.,np.ptp(z,axis=0).max()*.69+2)
    for j,a in enumerate(ax[0]):
        scene(a,c,center,h);header(a,['(a) 纵向制动','(b) 横向偏转','(c) 制动与偏转'][j])
        for k in (range(4),range(0,20,4),[0,5,6,7,9,10,11,13,14,15,17,18,19])[j]:
            track(a,np.vstack([c.center,p[k]]),[cyan,ego,coral,mint][k%4] if j!=1 else ([cyan,mint,coral,mint,coral][k//4]),'-' if k else '--',.98)
        mark(a,c.obj,c.center,c.obj.yaw,ego);bar(a,h,3)
    save(f,'motion')
if __name__=='__main__':
    if 'field' in sys.argv:field()
    else:
        replay(case(*R),[3,16,19],'rescue',['(a) 制动 6','(b) 偏转 -3.5','(c) 组合 6，-3.5'])
        replay(case(*T),[0,17,4],'cost',['(a) 保持直行','(b) 组合 2，-3.5','(c) 偏转 1.8'],int(case(*T).margin[:,:,17].min(0).argmin()))
        replay(case(*X),[0,2,9],'error',['(a) 保持直行','(b) 制动 4','(c) 组合 2，-1.8'])
        timeline();motion()
