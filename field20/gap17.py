from plates17 import *
def gap17():
    c=current(('rounD',21,680,26226));i=681
    f,ax=layout(1,3,2.40,.275,.27,gap=.055)
    a=ax[0,0];header(a,'(a) 环岛入口     0 s')
    mapview(a,c,[88,-65.5],16.6)
    for v,off in [(680,(11,-20)),(678,(-11,17)),(681,(1,15))]:
        track(a,np.vstack((c.cur[v].position,c.xy[0,18] if v==680 else c.gt[v][:,:2])),ego if v==680 else cyan,'-' if v==680 else '--',1.5,False)
        actor(a,c,v,off)
    scale(a,16.6,5)
    p=c.gt[i][-1,:2];q=c.xy[0,10,-1]
    for a,k,h in zip(ax[0,1:],[10,18],['(b) 小幅转向','(c) 大幅转向']):
        header(a,h+'    3.00 s')
        loc=c.xy[0,k,-1];theta=c.yaw[0,k,-1]
        mapview(a,c,(p+q)/2,6.3)
        print('ego',loc,'rear',p,'front',c.gt[678][-1,:2])
        track(a,c.xy[0,k],ego,'-',1.22,False)
        track(a,c.gt[i][:,:2],cyan,'--',1.22,False)
        actor(a,c,c.e,(-17,22),pos=loc,yaw=theta,edge=WHT)
        actor(a,c,i,(-23,14),pos=p,yaw=c.gt[i][-1,2],edge=WHT)
        note(a,.95,.105,'间隙 %.2f m'%gap(c,i,k,0)[-1],align='right')
        scale(a,6.3,2)
    keylines(f,[('自车 680 假设路径',ego,'-'),('邻车实测轨迹',cyan,'--')],y=.135,sz=8.25)
    savefig(f,'detail17')
if __name__=='__main__':gap17()
