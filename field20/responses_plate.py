from diagrams import *
import reactive as rx
from interaction import state_dict
def detail():
    d=pd.read_csv(m.out/'response.csv.gz').query('feedback and delay==.7 and kind=="merge"')
    f,ax=layout(2,3,2.73,.08,.215,space=.065)
    for j,key in enumerate([50,105]):
        b=rx.conditions('merge',384,58173).iloc[[key]]
        p=rx.S(**{k:v.to_numpy() for k,v in b.items()})
        z=rx.initial(0.,p,False)
        pose=m.poses([state_dict(z[0,0],0,0)])
        t=[];status=[]
        for name in ('single','full'):
            x=d[(d.case==key)&(d.policy==name)].iloc[0];k=int(x.a)
            st=rx.response(p,False,[a[:,0,k] for a in pose[:2]])[0]
            margin=rx.contacts(st);touch=np.where(margin.min(1)<=0)[0]
            assert bool(len(touch))==x.hit
            if len(touch):time=touch[0]
            status.append(k);t.append(st)
        print(key,status,(time+1)/25,[rx.contacts(a)[time].min() for a in t],flush=True)
        for l,a in enumerate(ax[j]):
            if j==0:header(a,['(a) 观测初态','(b) 制动或偏转择一','(c) 允许组合'][l])
            st=z[0] if l==0 else t[l-1][time]
            x0=p.merge_x[0]/2 if l==0 else np.mean([state[time,0,0] for state in t])
            a.set(xlim=(x0-11.8,x0+11.8),ylim=(-5.9,5.9),aspect='equal',xticks=[],yticks=[])
            for sp in a.spines.values():sp.set_visible(False)
            a.set_facecolor('#26394a')
            a.axhspan(-3.65,5.48,color='#505d68')
            for y in [-3.65,5.48]:a.axhline(y,color='#dae2df',lw=.8)
            a.axhline(1.825,color='#c4ccd3',ls=(0,(6,4)),lw=.72)
            for i,col in [(1,aux),(2,plum),(3,target),(0,ego)]:
                if l:track(a,t[l-1][:time+1,i,:2],col,'--' if i==3 else '-',1.05,False)
                car(a,st[i,:2],st[i,4],rx.W,rx.L,col,z=10+i)
                if i in (0,3):outline(a,rx.S(dimensions=[rx.W,1.5,rx.L]),st[i,:2],st[i,4],col)
            info='工况 '+str(key) if l==0 else '(%.0f, %+.1f)    %.2f s'%(m.B[status[l-1]],m.L[status[l-1]],(time+1)/25)
            tag(a,.02,.98,info)
            bar(a,11.8,3)
    save(f,'react')
if __name__=="__main__":detail()
