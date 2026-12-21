"""Non-increasing ego-risk selection on the previously frozen trajectories. No GT in the chooser."""
from sweep14 import *
D=out/'x17'
def choose(f,d,val,cost,eps=.05):
    i=np.arange(len(f))
    v=np.where(val,f,np.inf).min(1)
    gentle=(val&comfort&(f<=eps)).any(1)
    ok=val&(~gentle[:,None]|comfort)&(f<=np.where(v<=eps,eps,v+.02)[:,None])
    ok[f[:,0]<=eps,1:]=False
    def best(score,allowed):return order[np.where(allowed,score,np.inf)[:,order].argmin(1)]
    r=best(f+cost,ok)
    original=best(f+d+cost,ok)
    k=best(f+d+cost,ok&(f<=f[i,r,None]))
    assert ok[i,k].all() and (f[i,k]<=f[i,r]).all()
    return r,original,k
def main():
 t=pd.read_csv(out/'actions3.csv.gz')
 rows=[];samples=[]
 for split,g in [('main',t[~t.site]),('held',t[t.site]),('extra',pd.concat([pd.read_csv(f) for f in sorted((out/'v3').glob('*.rep.gz'))]))]:
    assert (np.arange(len(g))%20==g.action.to_numpy()).all()
    keep=g.road.to_numpy()[::20];i=np.arange(sum(keep))
    w,h,u,y,val,hit,add=[g[k].to_numpy().reshape(-1,20)[keep] for k in 'w h wp hp road hit new'.split()]
    effort=(B/6)**2+np.repeat([0.,.25,.25,1.,1.],4)
    for eps,c in itertools.product([.01,.025,.05,.075,.1],[0,.004,.008,.012,.016]):
        f=w+.5*(u-w);d=h+.5*(y-h)
        r,b,k=choose(f,d,val,c*effort,eps)
        for m,v in zip(['noH','free','locked'],[r,b,k]):
            rows.append([split,len(i),eps,c,m,(v!=0).sum(),hit[i,v].sum(),add[i,v].sum(),(v!=r).sum(),(v>=4).sum(),((v>=4)&(B[v]>0)).sum(),(f[i,v]>f[i,r]).sum(),(hit[i,v]&~hit[i,r]).sum(),(~hit[i,v]&hit[i,r]).sum()])
        if eps==.05 and c==.008:
            a=g.iloc[::20][keep][['ds','r','e','f']].copy()
            from scipy.optimize import linear_sum_assignment
            a=a.reset_index(drop=True)
            fixed=k.copy()
            for _,b0 in a.groupby(['ds','r']):
                ix=b0.index.values
                choices=k[ix]
                cost0=np.where(val[ix],w[ix],1e6)[:,choices]
                u0,l0=linear_sum_assignment(cost0)
                assert (cost0[u0,l0]<2).all()
                fixed[ix[u0]]=choices[l0]
            a['quota']=fixed;a['qhit']=hit[i,fixed];a['qadd']=add[i,fixed]
            a['split']=split;a['base']=r;a['old']=b;a['chosen']=k;a['hit']=hit[i,k];a['new']=add[i,k]
            a['state']=np.select([f[:,0]<=eps,(val&(f<=eps)&comfort).any(1),(val&(f<=eps)).any(1)],[0,1,2],default=3)
            samples.append(a)
 a=pd.concat(samples);print(a.groupby('split')[['qhit','qadd']].sum());a.to_csv(D/'locked_actions.csv.gz',index=False)
 df=pd.DataFrame(rows,columns='group n budget cost model changed hits new reselect turn combo raised induced cleared'.split())
 df.to_csv(D/'locked_sweep.csv',index=False)
 print(df.query('budget==.05 and cost==.008').to_string(index=False))
 print(a.query('split=="main"').groupby('state').hit.agg(['size','sum']))
 print(df.query('model=="locked" and cost==.008')[['group','budget','changed','hits']].to_string(index=False))
if __name__=='__main__':main()
