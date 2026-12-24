"""Recalculate the hold-action baselines under the upgraded predictive distribution."""
from replay import *
import torch,inspect,difflib
sys.path.insert(0,str(here/'tum/src'))
from experiments.solver.path_contact import inputs
from experiments.solver.comparison import scores
from collision_probability_estimation.torch_impl.coll_trajectories import traj_collvol_analytic
from collision_probability_estimation.torch_impl import coll_state_overlap as so
import collision_probability_estimation.torch_impl.coll_trajectories as ct
dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def stabilize(save_diff=True):
    old=inspect.getsource(so.point_collvol_analytic)
    pos='    # Gaussian quadrature integration'
    assert old.count(pos)==1
    revised=old.replace(pos,'''    # Only the standard normal integration abscissas are limited.
    # Slope/intercept remain those of the unmodified polygon edges.
    x_low = x_low.clamp(-8., 8.)
    x_high = x_high.clamp(-8., 8.)
'''+pos)
    if save_diff: (here/'tum_interval.diff').write_text(''.join(difflib.unified_diff(old.splitlines(True),revised.splitlines(True))))
    ns=vars(so).copy()
    exec(revised,ns)
    ct.point_collvol_analytic=ns['point_collvol_analytic']
def corners(obs):
    v=np.array([[s.dimensions[2],s.dimensions[0],0] for s in obs])
    return v[:,None]*np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])/2
@torch.inference_mode()
def official(p,grid=((0.,0.),),audit=False, *, curves=False):
    es,objects,preds,_,_=zip(*p)
    a=inputs(es,objects,preds)[0][:,0].reshape(-1,75,16)
    # Ego-local axes: the first coordinate points forward. This is a rigid
    # translation of each instantaneous experiment. No yaw uncertainty.
    t=np.stack([a[...,0],a[...,1],np.arctan2(a[...,4],a[...,5])],-1)
    c=np.zeros(t.shape+(3,),np.float32)
    s=a[...,[2,3,15,6]].reshape(*a.shape[:2],2,2)
    c[...,:2,:2]=s@s.swapaxes(-1,-2)
    obs=corners(objects).repeat(9,axis=0)
    res=[];counts=np.zeros(3,int)
    for i in range(0,len(grid),max(1,512//len(t))):
        g=grid[i:i+max(1,512//len(t))]
        z=np.zeros((len(g),75,3),np.float32);z[...,:2]=np.array(g)[:,None]
        _,v=traj_collvol_analytic(corners([es[0]]*len(g)),z,t,np.zeros(z.shape+(3,),np.float32),c,obs,False,dt=.04,device=dev)
        v=v.cpu().numpy()
        assert np.isfinite(v).all()
        counts+=np.array([v.size,(v<-.0001).sum(),(v>1.0001).sum()])
        m=(v.clip(0,1)*a[None,...,11]).reshape(len(g),-1,9,75).sum(2)
        combined=1-(1-m).prod(1)
        res.extend(combined if curves else combined.max(1))
    if audit:return [*res,*counts]
    return np.array(res)
def calculate(ds,r,t,mode,seed=37):
    a=dict(np.load(cache/f'{ds}_{r}.npz'))
    es,obs=state(a['eg']),state(a['target'])
    area=geometry(ds,r)[0];sh.prepare(area)
    _,xy,d,l,u,ok,p=predict(a,area,mode,seed)
    p[~a['gate'],:-1]=(softmax(l,axis=1)*(1-expit(u[:,None])))[~a['gate']]
    R=a['R']
    cov=(R[:,None,None]*(d[...,None,:]/1.644854)**2)@R[:,None,None].swapaxes(-1,-2)
    preds=list(zip(xy,cov[..., [0,0,1],[0,1,1]],p))
    idx=a['idx']
    result=[]
    for lo in range(0,len(es),48):
        hi=min(len(es),lo+48)
        ix=np.flatnonzero((idx>=lo)&(idx<hi))
        parts=[(es[idx[k]],obs[k],preds[k],None,0) for k in ix]
        eg,targets,pr,_,_=zip(*parts)
        glr=scores(eg,targets,pr,'conditional',hold=True)[:,0,0]
        u=inputs(eg,targets,pr)[0][:,:1].transpose(0,1,3,2,4).reshape(len(parts),75,9,1,16)
        peak=quadrature(u,[[0,0]],256)[...,0].clip(0,1)
        for index in range(lo,hi):
            ix1=np.flatnonzero(idx[ix]==index)
            result.append([*official([parts[i] for i in ix1],audit=True),1-(1-glr[ix1]).prod(),(1-(1-peak[ix1]).prod(0)).max()])
    ans=t.iloc[::20][['ds','r','e','f','group','w','hit']].copy()
    ans[['stable','calls','low','high','glr','peak']]=np.array(result)
    print(ds,r,len(ans),flush=True)
    return ans

if __name__=='__main__':
    stabilize()
    orig=pd.read_csv(here/'replay_axis37.csv.gz')
    vals=[]
    for (ds,r),t in orig.groupby(['ds','r']):
        dest=cache/f'compare_{ds}_{r}.csv'
        if not dest.exists():calculate(ds,r,t,'axis').to_csv(dest,index=False)
        vals.append(pd.read_csv(dest))
    z=pd.concat(vals,ignore_index=True)
    z.to_csv(here/'ranking.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    res=pd.DataFrame([dict(group=g,n=len(t),positives=t.hit.sum(),**{k:average_precision_score(t.hit,t[k]) for k in ['glr','stable','peak','w']}) for g,t in z.groupby('group')])
    print(res.to_string(index=False),z[['calls','low','high']].sum())
    res.to_csv(here/'ranking.csv',index=False)
