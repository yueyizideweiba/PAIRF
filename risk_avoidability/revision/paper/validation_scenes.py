"""Held-out recordings, localization errors, responsive following and pose sensitivity."""
from illustrations import *
from method import corners

def locations():
    f,ax=layout(1,3,2.47,.27)
    for a,(ds,r,e,t,h,offset,sec) in zip(ax[0],[
        ('inD',30,136,9900,16,[-11,-4],3),('exiD',53,193,6400,23,[33,-18],3),('highD',60,142,2025,23,[-79,0],3)]):
        c=from_case(ds,r,e,t,work)
        scene(a,c,c.center+offset,h)
        times=np.arange(1,25*sec+1)/25.
        pos,yaw=geometry([c.obj],times)
        for i in c.ids:
            p=c.tr[i][t+len(times)]
            track(a,[c.tr[i][u].position for u in range(t,t+len(times)+1)],white,'--',.93,False)
            mark(a,c.cur[i],p.position,p.yaw,aux)
        for b,col in [(0,ego),(1,plum)]:
            path=pos[0,0,b]
            track(a,path,col,lw=1.67)
            mark(a,c.obj,path[-1],yaw[0],col)
        tag(a,.03,.965,f'自车 {e}')
        header(a,f'{ds}   录像 {r}   帧 {t}')
        bar(a,h)
    foot(f,'黄色为保持原速，蓝色为制动 2 m/s²，白色为邻车实测位置。两辆彩色车代表同一自车的两种选择。')
    save(f,'10_locations')

def errors():
    f,ax=layout(3,3,4.32,.275)
    for j,(name,hx,dx,dz) in enumerate([frames[i] for i in [0,2,3]]):
        c=view(name)
        with np.load(home/'cache'/f'plates_{name}.npz') as g:
            y=g['truth'].astype(bool);q=g['scores'][2]>=.5
            usable=~g['mask']
            x,z=g['x'],g['z'];d=(x[1]-x[0])/2
            for k,a in enumerate(ax[j]):
                focus=[(51.65,-36.15),(104.,23.5),(369.,-171.)][j]
                scene(a,c,focus,[8,12,11][j])
                if j==0:header(a,['(a)  实测邻车回放','(b)  PAIRF 分值达到 0.5','(c)  误报与漏报的起点'][k])
                layers=[[(y,'#42DCC8')],[(q,'#42DCC8')],[(q&~y,'#ff8753'),(y&~q,'#4AC4FF')]][k]
                for mask,col in layers:
                    layer=np.zeros((*mask.shape,4))
                    layer[mask&usable]=[*to_rgb(col),.85 if k==2 else .55]
                    layer[~usable]=[.62,.63,.72,.4]
                    a.imshow(layer,extent=(x[0]-d,x[-1]+d,z[0]-d,z[-1]+d),origin='lower',interpolation='nearest',aspect='equal',zorder=3)
                if k==0:tag(a,.02,.968,name);bar(a,[8,12,11][j],2)
                cars(a,c)
    foot(f,'青绿色为接触起点，橙色为误报，蓝色为漏报。浅灰色位置起步时车体已重叠，不参与评价。')
    save(f,'legacy_metrics')
def interactive():
    r=pd.read_csv(home/'study/control_shift_traces.csv.gz')
    r=r[(r.delay==.7)&(r.lag==.8)]
    f,ax=layout(3,2,3.34,.265,.23,space=.075)
    for col,(case,title) in enumerate([(203,'工况 203   新策略前后均无接触'),(99,'工况 99   新策略仍发生后向接触')]):
        for j,(name,label) in enumerate([('hybrid','原预制动'),('idm','IDM'),('pairf','PAIRF 加净距约束')]):
            a=ax[j,col]
            m=r[(r.case==case)&(r.policy==name)]
            assert len(m)
            p=m.iloc[-1]
            positions=[-p.gap_rear-4.6,0,p.gap_front+4.6]
            center=.5*(positions[0]+positions[2])
            lane(a,center-17.5,center+17.5,4.64)
            if not j:header(a,title)
            for v,co in zip(positions,[plum,ego,target]):car(a,(v,0),np.pi/2,2.28,4.6,co)
            hit=min(p.gap_front,p.gap_rear)<=0
            if hit:rose(a,(2.3 if p.gap_front<=0 else -2.3,0))
            event=('前向接触' if p.gap_front<=0 else '后向接触') if hit else '无接触'
            tag(a,.027,.951,label,fs=8.05)
            tag(a,.976,.951,f'{p.t:.2f} s  {event}',ha='right',color='#FFB488' if hit else '#BFF7DF',fs=7.9)
            a.text(center,-1.9,'后距 %.2f m          前距 %.2f m'%(max(p.gap_rear,0),max(p.gap_front,0)),fontsize=7.8,color=white,ha='center',va='center')
    foot(f,'蓝色为后车，黄色为自车，绿色为前车。每幅停在首次接触时刻或第 5 秒，车距均从保险杠起算。')
    save(f,'legacy_feedback')
def angles():
    c=data('inD');i=4
    obs=c.cur[i]
    q,R=inputs([c.obj],[obs],[c.pred[i]],steps=15,stable=False)
    w,_=inputs([c.obj],[obs],[c.pred[i]],steps=15,stable=True)
    q,w=q[0,0],w[0,0]
    def margin(s):
        x,y=s[...,0],s[...,1]
        return np.maximum.reduce([abs(x)-s[...,7],abs(y)-s[...,8],abs(x*s[...,5]+y*s[...,4])-s[...,9],abs(x*s[...,4]-y*s[...,5])-s[...,10]])
    # Same sampled path for both orientations. No aiming at the measured outcome.
    def find():
        for n,(u,v) in enumerate(draws(256)):
            vals=[]
            for s in [q,w]:
                z=s.copy()
                z[...,0]+=u*s[...,2]+v*s[...,3];z[...,1]+=u*s[...,15]+v*s[...,6]
                vals.append(margin(z))
            for k in np.argsort(-q[:,0,11]):
                if vals[0][k].min()<=0 and vals[1][k].min()>.3:
                    return k,vals[0][k].argmin(),n,z
        raise ValueError('No path with a pose effect')
    k,t,n,z=find()
    pos,ang=geometry([c.obj],np.arange(1,16)/5)
    pt=pos[0,0,0,t]
    loc=z[k,t,:2]@R[0].T+pt
    f,ax=layout(1,3,2.02,.25)
    for j,a in enumerate(ax[0]):
        scene(a,c,.5*(pt+loc)+[0,1.5 if j==0 else 0],12 if j==0 else 7.55)
        header(a,['(a)  观测初态','(b)  以微小位移更新航向','(c)  保留上次稳定航向'][j])
        if j==0:
            cars(a,c);track(a,np.vstack([c.center,pos[0,0,0,:t+1]]),ego,'--')
            tag(a,.035,.96,'inD   335 与 4')
        else:
            s=q if j==1 else w
            yaw=ang[0]+np.arctan2(s[k,t,4],s[k,t,5])
            for o,x,d,co in [(obs,loc,yaw,target),(c.obj,pt,ang[0],ego)]:
                mark(a,o,x,d,co)
                a.add_patch(Polygon(corners(x,d,o.dimensions[0],o.dimensions[2]),ec=coral if j==1 else cyan,fill=False,lw=1.2,zorder=17))
            tag(a,.034,.96,'%.1f s   '%((t+1)/5)+('相交' if j==1 else '未相交'))
    print('inD sample',k,n,t)
    foot(f,'矩形为相交检验使用的车身边界。后两图固定同一时刻的两车中心，只改变 4 号车的航向。')
    save(f,'12_angles')
if __name__=='__main__':
    angles();locations()
