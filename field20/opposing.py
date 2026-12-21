"""Comparison at two observed decision times, fixed other tracks. Match first contact for both actions."""
from plates import *
from triad_query import evaluate
def gap(c,i,k,j):
    gt=c.gt[i]
    ang=c.yaw[j,k];dx,dz=(gt[:,:2]-c.xy[j,k]).T
    w,_,l=c.obj.dimensions;ow,_,ol=c.cur[i].dimensions;h=gt[:,2]
    C,D=abs(np.cos(h-ang)),abs(np.sin(h-ang))
    def sep(a,l,w,ol,ow):
        return np.maximum(abs(dx*np.sin(a)+dz*np.cos(a))-(l+ol*C+ow*D)/2,abs(dx*np.cos(a)-dz*np.sin(a))-(w+ow*C+ol*D)/2)
    v=np.maximum(sep(h,ol,ow,l,w),sep(ang,l,w,ol,ow))
    assert np.isclose(v.min(),c.margin[c.ids.index(i),j,k],atol=.00001)
    return v
def draw():
    f,ax=layout(2,3,4.28,.045,.22,gap=.025,space=.035)
    for row,(frame,k,i) in enumerate([(21187,1,555),(21269,17,557)]):
        c=get(('rounD',21,556,frame))
        obs=c.cur[i];o=c.obj
        pred=evaluate(c.obj,{i:c.cur[i] for i in c.ids},c.raw,m.surface('rounD',21))
        print(frame, pred['ids'], pred['introduced'][:,k,:], pred['contact'][:,k,:],flush=True)
        assert k==c.ref and pred['action']==[1,0][row]
        gt=c.gt[i]
        G=np.array([gap(c,i,a,1) for a in (k,0)])
        t=np.flatnonzero((G<=0).any(0))[0]
        print(frame,'contact', (t+1)/25, G[:,t], (gt[t,:2],c.xy[1,[0,k],t]),flush=True)
        assert (G[row,t]>0) and (G[1-row,t]<=0)
        for j,a in enumerate(ax[row]):
            if not row:header(a,['(a) 实测起点','(b) 场景基准','(c) 限制逐车新增'][j])
            u=k if j==1 else 0
            path=c.xy[1,u];pos=path[t] if j else c.center;p=gt[t,:2] if j else obs.position
            center=(c.xy[1,[0,k],t].mean(0)+p)/2 if j else (np.array(p)+pos)/2
            if not row:center+=np.array([2.5,1.0])
            radius= [20.8,9.1][row]
            mapview(a,c,center,radius)
            if j:
                track(a,path[:t+1],ego);track(a,gt[:t+1,:2],cyan)
            hit=j and G[j-1,t]<=0
            edge=coral if hit else WHT
            if not row:
                loc=c.gt[557][t] if j else np.array([*c.cur[557].position,c.cur[557].yaw])
                actor(a,c,557,(11,12),co=target,pos=loc[:2],yaw=loc[2])
            actor(a,c,c.e,(-21,-8) if not row else (-15,24 if pos[1]>p[1] else -24),edge=edge,pos=pos,yaw=c.yaw[1,u,t] if j else o.yaw)
            actor(a,c,i,(24,12) if not row else (14,-24 if pos[1]>p[1] else 24),co=aux if not row else target,edge=edge,pos=p,yaw=gt[t,2] if j else obs.yaw)
            label=('帧 '+str(frame)+'　0 s') if not j else (('保持' if j==2 else ['制动','组合'][row])+'　%.2f s　'%((t+1)/25)+('接触' if hit else '分离'))
            note(a,.038,.935,label)
            scale(a,radius,5 if not row else 3)
    save(f,'opposing')
if __name__=='__main__':draw()
