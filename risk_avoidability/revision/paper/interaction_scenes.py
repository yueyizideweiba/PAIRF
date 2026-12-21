"""Recreate 50 Hz positions from the frozen controller and verify against the saved 5 Hz experiment."""
import interaction as sim
from interaction_stats import read
from interaction_stress import crowded
from field_scenes import *
from method import corners
from unittest.mock import patch
cases=[('test','merge',18,'gap',1.80),('test','cross',0,'gap',1.96),
       ('test','merge',78,'hard',2.10),('stress','cross',79,'hard',3.98)]
def recreate():
    net=sim.J.PredictorQTP(str(sim.ROOT/'full_37.pt'));net.model.to(sim.J.device)
    cal=sim.J.CF.load(str(sim.ROOT/'region.json'))
    for idx,(split,kind,case,ref,t) in enumerate(cases):
        base=sim.conditions(kind,192,93401+(kind=='cross')) if split=='test' else crowded(kind)
        obs=[]
        check=sim.contacts
        def track_state(u):
            obs.append(u.copy())
            return check(u)
        with patch.object(sim,'contacts',track_state):
            d,tr=sim.simulate(net,cal,kind,base.iloc[[case]],.7,[ref,'full'])
        orig,z=read(split,kind)
        z=z[(z.case==case)&z.policy.isin([ref,'full'])].sort_values(['policy','t'])
        tr=tr.sort_values(['policy','t'])
        np.testing.assert_allclose(z[['t','act','x0','z3','x3']],tr[['t','act','x0','z3','x3']],atol=1.e-6,equal_nan=True)
        pos=np.array(obs)
        ti=int(round(t*50))
        assert len(pos)>ti and min(d.stop)>=t
        print(kind,case,'@',t,'xy',pos[ti,:,[0,3],:2].round(2),'events',d.contact.tolist(),flush=True)
        np.savez_compressed(home/'cache'/('rollout_%d.npz'%idx),state=pos,cross=kind=='cross',cx=d.cx.iloc[0],t=t,ref=ref)
def roadway(a,x0,x1,h,cx):
    a.set(xlim=(x0,x1),ylim=(-h,h),aspect='equal',xticks=[],yticks=[])
    for sp in a.spines.values():sp.set_visible(False)
    a.set_facecolor('#adc2ad')
    def rect(x,y,w,b,c,z=1):
        a.add_patch(Rectangle((x,y),w,b,fc=c,ec='none',zorder=z))
    road='#576571'
    y=2.05 if cx is not None else 5.64
    rect(x0,-2.65,x1-x0,y+3.25,'#d5d8cc');rect(x0,-2.13,x1-x0,y+2.22,road)
    for r in [-1.91,y-.16]:a.axhline(r,c='white',lw=.68)
    if cx is None:a.axhline(1.82,c='white',lw=.7,ls=(0,(6,5)))
    else:
        rect(cx-2.63,-h,5.26,2*h,'#d5d8cc')
        rect(cx-2.18,-h,4.36,2*h,road)
        rect(cx-3.2,-1.95,6.4,3.9,road)
        for q in [-1,1]:
            a.plot([cx+q*1.95]*2,[2.,h],lw=.7,c='white')
            a.plot([cx+q*1.95]*2,[-2.,-h],lw=.7,c='white')
    for r in (-1,1):
        yy= (-2.65-h)*.5 if r<0 else (y+.6+h)*.5
        if yy>y+1.6 or yy<-3.7:
            for x in np.arange(x0+2,x1,4.5):
                if cx is not None and abs(cx-x)<4.:continue
                a.add_patch(Circle((x,yy),.98,fc='#8FAE95',ec='none'))
                a.add_patch(Circle((x-.15,yy+.17),.75,fc='#97B59D',ec='none'))
def draw(second=False):
    H=3.29 if second else 3.67
    f,ax=layout(2,3,H,.225,.23,.024,.05)
    for j in range(2):
        k=j+2*int(second)
        split,kind,case,ref,t=cases[k]
        d=np.load(home/'cache'/('rollout_%d.npz'%k))
        z=d['state'];ti=round(t*50);cx=float(d['cx']) if kind=='cross' else None
        xmid=cx if cx is not None else z[ti,:,0,0].mean()+1.
        for m,a in enumerate(ax[j]):
            b=max(m-1,0);idx=ti if m else 0
            if not j:header(a,['(a)  四车初态','(b)  '+('只计接触' if second else '仅净距约束'),'(c)  PAIRF 联合决策'][m])
            if not m:
                xs=z[0,0,:,0];mid=(xs.max()+xs.min())/2
                h=(xs.max()-xs.min())/2+6.
                if cx is not None:h=max(h,abs(z[0,0,3,1])*1.85+6)
            else:
                mid=xmid;h=10.2 if kind=='merge' else 14.5
            height=h*a.get_position().height*H/(width*a.get_position().width)
            roadway(a,mid-h,mid+h,height,cx)
            if m:
                for i,color in [(0,ego),(3,mint)]:
                    track(a,z[:idx+1,b,i,:2],color,'-',1.25,False)
            for i,col in [(1,aux),(2,plum),(3,target),(0,ego)]:
                x,y,_,_,theta=z[idx,b,i]
                car(a,(x,y),theta,sim.W,sim.L,col,z=12)
            if m:
                event=(sim.contacts(z[idx,b:b+1])<=0).any()
                for actor in [0,3]:
                    u=z[idx,b,actor]
                    a.add_patch(Polygon(corners(u[:2],u[4],sim.W,sim.L),ec='#FF7355' if event else 'white',lw=.8,fill=False,zorder=18))
                margin=sim.contacts(z[idx,b:b+1])[0,2]
                tag(a,.97,.14,(f'轴裕度 {margin*1000:.1f} mm' if abs(margin)<.01 else f'轴裕度 {margin:.2f} m'),ha='right',fs=7.15)
                tag(a,.03,.94,'%.2f s   '%t+('接触' if event else '分离'),color='#ffb99c' if event else white,fs=7.7)
                bar(a,h)
            else:
                for actor in [0,1,2,3]:
                    v=z[0,0,actor];direction=v[2:4]/max(.1,np.linalg.norm(v[2:4]))
                    a.add_patch(FancyArrowPatch(v[:2]+direction*2.5,v[:2]+direction*min(h*.25,2.5+.55*np.linalg.norm(v[2:4])),color=white,arrowstyle='-|>',mutation_scale=6,lw=.88,zorder=9))
                tag(a,.03,.95,['切入','交叉'][j]+'  '+str(case),fs=7.9)
                bar(a,h,10)
    foot(f,'黄车为自车，绿车为交互对象，蓝车跟随自车，白车在前方。后两列同步放大冲突位置。')
    save(f,'11_feedback' if second else 'S8_metrics')
if __name__=='__main__':recreate();draw();draw(True)
