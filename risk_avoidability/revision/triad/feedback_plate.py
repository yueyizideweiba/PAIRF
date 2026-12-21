"""Roll selected interventions again from the recorded action indices and seeds."""
from diagrams import *
import replan as rx

def draw():
    data=pd.read_csv(m.out/'replan.csv.gz').query('stage=="update" and kind=="merge"')
    samples=[11,60]
    base=rx.conditions('merge',192,92931).iloc[samples]
    p=rx.S(**{k:q.to_numpy() for k,q in base.items()})
    state=rx.initial(0.,p,False)
    traj=[];gap=[]
    for key in ('brake','full'):
        d=data[data.policy==key].set_index('case').loc[samples]
        prior=rx.straight(p)
        for k,t in enumerate(rx.revisions):
            paths,valid=rx.plans(prior,t)
            a=d['a'+str(k)].clip(lower=0).astype(int).to_numpy()
            assert valid[np.arange(2),a].all()
            prior=paths[np.arange(2),a]
        z=rx.response(p,False,(prior[...,:2],prior[...,2]))
        contacts=rx.contacts(z.reshape(-1,4,5)).reshape(2,75,6)
        np.testing.assert_array_equal(contacts.min((1,2))<=0,d.hit.values)
        gap.append(contacts)
        traj.append(z)
    f,ax=layout(2,3,2.84,.035,.23,space=.051)
    for j,case in enumerate(samples):
        tick=np.flatnonzero(np.minimum(gap[0][j],gap[1][j]).min(1)<=0)[0]
        print(case,'time',(tick+1)*.04,'pair index',gap[j][j,tick].argmin(),'min gap',[v[j].min() for v in gap])
        for l,a in enumerate(ax[j]):
            if j==0:header(a,['(a) 切入初态','(b) 仅制动重选','(c) 制动与转向重选'][l])
            st=state[j] if l==0 else traj[l-1][j,tick]
            x0=p.merge_x[j]/2 if not l else (traj[0][j,tick,0,0]+traj[1][j,tick,0,0])/2
            ext=15.2 if not l else 9.6
            a.set(xlim=(x0-ext,x0+ext),ylim=(-.535*ext,.535*ext),aspect='equal',xticks=[],yticks=[])
            for sp in a.spines.values():sp.set_visible(False)
            a.set_facecolor('#283946')
            a.axhspan(-3.65,5.48,color='#4d5966')
            for y in [-3.65,5.48]:a.axhline(y,color='#dee4ed',lw=.8)
            a.axhline(1.825,color='#d6dbe2',ls=(0,(6,4)),lw=.72)
            for i,col in [(1,aux),(2,plum),(0,ego),(3,target)]:
                if l:track(a,traj[l-1][j,:tick+1,i,:2],col,'--' if i==3 else '-',1.1,False)
                car(a,st[i,:2],st[i,4],rx.W,rx.L,col,z=10+i)
            for i,col in [(0,ego),(3,target)]:outline(a,rx.S(dimensions=[rx.W,1.5,rx.L]),st[i,:2],st[i,4],col)
            label='工况 '+str(case) if l==0 else ('接触' if gap[l-1][j,tick].min()<=0 else '分离')+'  %.2f s'%((tick+1)/25)
            tag(a,.02,.97,label)
            bar(a,ext,3)
    save(f,'rolling')
if __name__=='__main__':draw()
