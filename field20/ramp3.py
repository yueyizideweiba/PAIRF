from plates3 import *
key=('exiD',53,737,24525)
def ramp():
    c=current(key)
    print(c.cur.keys(),c.sel,c.ref,c.margin[:,:,[4,12]])
    i=c.ids[c.margin[:,:,4].min(1).argmin()]
    j=c.margin[c.ids.index(i),:,4].argmin()
    gap4=gap(c,i,4,j)
    t=np.flatnonzero(gap4<=0)[0]
    print('ramp',i,j,t+1,c.tab.loc[[4,12],['w','h']])
    gt=c.gt[i];targetpos=gt[t,:2];selfpos=c.xy[j,[4,12],t]
    org=(targetpos+selfpos.mean(0))*.5
    d=evalbatch(lookup(key)[0][1],256)
    print(d.loc[[4,12]],np.round(targetpos,3),np.round(selfpos,3),c.center,c.cur[i].position)
    f,ax=layout(1,3,1.90,.04,.225,gap=.03)
    for h,a in enumerate(ax[0]):
        k=4 if h==1 else 12
        header(a,['(a) 匝道交互起点','(b) 小幅转向','(c) 大幅转向'][h])
        p=targetpos if h else np.array(c.cur[i].position)
        q=c.xy[j,k,t] if h else c.center
        cen=org if h else (p+q)*.5
        hw=9.2 if h else max(np.max(abs(p-q)*[.6,.85])+4.5,11)
        mapview(a,c,cen,hw);lanes(a,c,'#dbf4d4')
        if h:
            track(a,gt[:t+1,:2],cyan)
            track(a,c.xy[j,k,:t+1],ego)
        else:
            for k1 in [4,12]:track(a,c.xy[j,k1],ego,'--' if k1==4 else '-',1)
        s=1 if p[1]>q[1] else -1;edge=coral if h==1 else WHT
        actor(a,c,c.e,(-18,-19*s),pos=q,yaw=c.yaw[j,k,t] if h else c.obj.yaw,edge=edge)
        actor(a,c,i,(21,-13) if not h else (18,19*s),pos=p,yaw=gt[t,2] if h else c.cur[i].yaw,edge=edge)
        note(a,.04,.92,'起点' if not h else ('%.2f s　'%((t+1)/25)+('接触' if h==1 else '分离')))
        scale(a,hw,4 if h else 8)
    save(f,'ramp3')
if __name__=='__main__':ramp()
