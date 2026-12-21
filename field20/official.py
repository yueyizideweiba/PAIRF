"""TUM-AVS official implementation. Use the complete analytic trajectory routine without editing source."""
from recheck import *
import sys,torch,os
sys.path.insert(0,os.environ.get('TUM_SRC','/tmp/tumprob/src'))
from collision_probability_estimation.torch_impl.coll_trajectories import traj_collvol_analytic
from collision_probability_estimation.torch_impl import coll_state_overlap as so
pin='60bc52ad05d77d302f0bf1c57edb45c146ab5d14'
dev=torch.device('cuda')
def corners(obs):
    v=np.array([[s.dimensions[2],s.dimensions[0],0] for s in obs])
    return v[:,None]*np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])/2
@torch.inference_mode()
def official(p,grid=((0.,0.),),audit=False):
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
        res.extend((1-(1-m).prod(1)).max(1))
    if audit:return [*res,*counts]
    return np.array(res)
def fetch(f):
    ds,r,rows=pickle.loads(f.read_bytes())
    missing,log=vet(ds,r,rows)
    return filter_rows(ds,r,rows,missing)[0][-1]
def compute(f):
    dest=work/(f.name+'.tum')
    if dest.exists():return
    rows=fetch(f)
    vals=[]
    for e,t,p in rows:vals.append([e,t['frame'],*official(p,audit=True)])
    pd.DataFrame(vals,columns='e f tum calls low high'.split()).to_csv(dest,index=False)
    print(f.name,len(vals),np.array(vals)[:,3:].sum(0),flush=True)
if __name__=='__main__':
    for f in sorted(site.glob('*_*'))+sorted(tmp.glob('*_*')):compute(f)
