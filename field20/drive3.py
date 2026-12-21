"""Synchronized simulation crops, ending on the first contact of either controller."""
from plates import *
from symbols import keylines
import loop as l,conditional as co
def render(reverse=False):
    source='nopair' if reverse else 'brake'
    spec=[('merge',90217,11),('merge',90217,415)] if reverse else [('merge',90451,61),('cross',90452,79)]
    fig,ax=layout(2,3,3.52,.23,.23,gap=.025,space=.07)
    for j,(kind,seed,i) in enumerate(spec):
        b=l.generate(kind,512,seed).iloc[[i]]
        vs=[]
        for pol in [source,'pair']:
            trace,cmd=l.simulate(kind,b,pol,18,True)
            q=trace[0];gap=l.contacts(q)
            ts=np.where((gap<=0).any(-1))[0]
            stop=ts[0] if len(ts) else 125
            test=pd.read_csv(m.out/'conditional'/f'{seed-int(kind=="cross")}_512_18_{kind}_{pol}.csv').iloc[i]
            assert stop==test.stop and bool(len(ts))==test.hit
            vs.append((q,cmd[:,2].astype(int),gap,stop))
        t=min(v[-1] for v in vs)
        print(kind,seed,i,t,*[v[1].tolist() for v in vs],flush=True)
        for h,a in enumerate(ax[j]):
            q,k,g,stop=vs[max(h-1,0)]
            if not j:header(a,['(a) 两车相对位置','(b) 不计逐车新增' if reverse else '(b) 仅允许制动','(c) 分级联合决策'][h])
            u=t if h else (max(0,t-27) if not reverse else t-33)
            pt=q[u,[0,3],:2];cx=pt[:,0].mean()-1.
            if h:cx=np.mean([v[0][u,[0,3],0].mean() for v in vs])-1.
            hw=10.8 if h else 12.8
            w=a.get_position()
            hy=hw*w.height*fig.get_figheight()/(w.width*width)
            if kind=='cross' and not h:hy=max(hy,abs(pt[1,1])*.5+4.4);hw=hy*w.width*width/(w.height*fig.get_figheight())
            cy=0 if kind=='cross' and h else (pt[:,1].mean() if kind=='cross' else .8)
            a.set(xlim=(cx-hw,cx+hw),ylim=(cy-hy,cy+hy),xticks=[],yticks=[])
            a.set_aspect('equal');a.set_autoscale_on(False)
            a.set_facecolor('#809786')
            for sp in a.spines.values():sp.set_visible(False)
            top=3.65 if kind=='cross' else 5.475
            a.axhspan(-3.65,top,fc='#525f6e')
            for y in [-3.65,top]:
                a.axhline(y,color=WHT,lw=.7)
            if kind=='merge':a.axhline(1.825,lw=.8,color=WHT,ls=(0,(7,4)))
            else:
                b0=q[0,3,0]
                a.axvspan(b0-1.825,b0+1.825,fc='#525f6e',zorder=2.4)
                for s in [-1,1]:
                    a.plot([b0+s*1.825]*5,[cy-hy,-3.65,np.nan,3.65,cy+hy],color=WHT,lw=.6,zorder=2.6)
            for o,col in [(0,ego),(3,cyan)]:
                track(a,q[max(0,u-32):u+1,o,:2],col,'-' if not o else '--',1.43)
            for o in [0,3,1,2]:
                pos=q[u,o,:2]
                if o in [1,2] and (abs(pos[0]-cx)>hw-1.1):continue
                sg=(1 if pt[1,1]>=pt[0,1] else -1)
                off=[(-18,-18*sg),(0,18),(-4,15),(17,18*sg)][o]
                if kind=='cross' and not h:off=[(-23,-8),(0,18),(-4,15),(22,2)][o]
                hit=(u==stop and stop<125 and o in (0,3))
                entity(a,S(cls='car',dimensions=(l.W,1.5,l.L)),pos,q[u,o,4],[ego,aux,aux,plum][o],['自车 E','前车 F','后车 R','交互车 C'][o],off,coral if hit else white)
            state='接触' if stop==u else '分离'
            note(a,.04,.917,('工况 %d'%i if not h else state)+'　%.2f s'%(u/25))
            scale(a,hw,4)
            if h:print('D',i,h,g[u,2],q[u,:,[0,1]].round(1).tolist(),flush=True)
    keylines(fig,[('自车运动轨迹',ego,'-'),('交互车运动轨迹',cyan,'--'),('相交车身边界',coral,'-')])
    save(fig,'balance3' if reverse else 'closed3')
if __name__=='__main__':
    co.activate()
    render();render(True)
