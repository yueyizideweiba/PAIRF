"""Official GSSM-current inference and frozen weights. Max over the same neighbor IDs."""
import sys, json, pickle
from fetch_external import source,root,digest
from external_field import out,here,work,groups,example,measure,basis
from paired_study import files,tmp
import torch,numpy as np,pandas as pd
sys.path.insert(0,str(source))
from src_posterior_inference.model import GSSM
from src_safety_evaluation.validation_utils.utils_evaluation import get_GSSM,torch_intensity
from src_safety_evaluation.validation_utils.utils_features import segment_data,coortrans

from fetch_external import weights
dev='cuda' if torch.cuda.is_available() else 'cpu'

def load(name):
    path=root/(name+'.pth')
    assert digest(path)==weights[name]
    avg=torch.optim.swa_utils.AveragedModel(GSSM(encoder_selection=['current']))
    avg.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'),strict=True)
    # Its combi_encoder closes over self. Bind the loaded state to a fresh instance.
    network=GSSM(encoder_selection=["current"])
    network.load_state_dict(avg.module.state_dict(),strict=True)
    return network.eval().to(dev)

def features(es,os,legacy):
    v={}
    for k,states in [('ego',es),('sur',os)]:
        y=np.array([s.yaw for s in states])
        x,z=np.array([s.position for s in states]).T
        h,b=np.sin(y),np.cos(y)
        if legacy:x,z,h,b=z,x,b,h
        speed=np.linalg.norm([s.velocity for s in states],axis=1)
        for key,val in dict(x=x,y=z,hx=h,hy=b,v=speed,vx=speed*h,vy=speed*b,acc=np.zeros(len(y))).items():
            v[key+'_'+k]=val
    df=pd.DataFrame(v)
    dim=np.array([[s.dimensions[2] for s in es],[s.dimensions[2] for s in os],
                [(e.dimensions[0]+o.dimensions[0])/2 for e,o in zip(es,os)]])
    X,gap=matrix(df,dim)
    # Check against the upstream feature pipeline. The chosen network reads no history.
    if not hasattr(features,str(legacy)):
        for j in range(min(4,len(df))):
            k=es[j].dimensions;l=os[j].dimensions
            d=df.iloc[[j]*27].copy().reset_index(drop=True)
            d['time']=np.arange(27)*.1;d['event_id']=0;d['target_id']=1
            dims=dict(ego_length=k[2],target_length=l[2],ego_width=k[0],target_width=l[0])
            _,cur,s,_=segment_data(d,dims)
            np.testing.assert_allclose(X[j],np.delete(cur[0],11),atol=1.e-7)
            np.testing.assert_allclose(gap[j],s[0])
        setattr(features,str(legacy),True)
    return X,gap

def matrix(df,dim):
    ev=coortrans.transform_coor(df,'ego')
    rel=coortrans.transform_coor(df,'relative')
    v1=df.vx_ego**2+df.vy_ego**2
    v2=df.vx_sur**2+df.vy_sur**2
    dv=(df.vx_ego-df.vx_sur)**2+(df.vy_ego-df.vy_sur)**2
    X=np.array([*dim,
                ev.vy_ego,ev.vx_sur,ev.vy_sur,v1,v2,dv,np.sqrt(dv)*np.sign(v1-v2),
                coortrans.angle(0,1,ev.hx_sur,ev.hy_sur),coortrans.angle(1,0,rel.x_sur,rel.y_sur)]).T
    gap=np.hypot(rel.x_sur,rel.y_sur).values
    return X,gap

def observed():
    sets=[]
    for split,paths in [('original',[tmp/p.stem for p in files()]),('heldout',sorted(work.glob('*_*')))]:
        for path in paths:
            ds,r,rows=pickle.loads(path.read_bytes())
            es,os,*_=zip(*(part for e,t,pp in rows for part in pp))
            X,gap=features(es,os,ds=='highD')
            info=[(split,ds,r,e,t['frame'],len(pp)) for e,t,pp in rows]
            sets.append((info,X,gap))
    a=pd.DataFrame([x for info,_,_ in sets for x in info],columns='split ds r e f n'.split())
    X=np.vstack([x for _,x,_ in sets]);s=np.concatenate([s for _,_,s in sets])
    for name in weights:
        model=load(name)
        _,_,q=get_GSSM([X,s],model,dev)
        a[name]=np.maximum.reduceat(q,a.n.cumsum().values-a.n.values)
        print(name,len(q),q.min(),q.max(),flush=True)
    a.to_csv(out/'gssm.csv.gz',index=False)

@torch.no_grad()
def grid(model,e,os,g,legacy):
    # Translate the ego center only. Of the 12 current-state features, only spacing
    # direction changes. Distance is evaluated separately by the released intensity function.
    X,s=features([e]*len(os),os,legacy)
    R=basis(e)
    delta=np.subtract([o.position for o in os],e.position)[:,None,:]-(g@R.T)[None]
    def velocity(x):
        return np.linalg.norm(x.velocity)*np.array([np.sin(x.yaw),np.cos(x.yaw)])
    axis=velocity(e)-np.array([velocity(o) for o in os])
    axis[np.linalg.norm(axis,axis=1)==0]=[np.sin(e.yaw),np.cos(e.yaw)]
    if legacy:axis=axis[:,::-1];delta=delta[:,:,::-1]
    x,y=coortrans.rotate_coor(axis[:,0:1],axis[:,1:2],delta[:,:,0],delta[:,:,1])
    f=np.repeat(X[:,None],len(g),axis=1)
    f[:,:,-1]=coortrans.angle(1,0,x,y)
    b=torch.tensor(f.reshape(-1,12),device=dev,dtype=torch.float32)
    d=torch.tensor(np.hypot(x,y).reshape(-1),device=dev,dtype=torch.float32)
    q=[]
    for i in range(0,len(b),2048):
        mu,var=model(b[i:i+2048])
        q.append(torch_intensity(d[i:i+2048],mu.reshape(-1),log_var=var.reshape(-1)))
    ans=torch.cat(q).reshape(len(os),len(g)).amax(0).cpu().numpy()
    if (g==0).all(1).any():
        ref=get_GSSM([np.vstack([X,X]),np.tile(s,2)],model,dev)[2].max()
        zero=np.argmin((g*g).sum(1))
        np.testing.assert_allclose(f[:,zero,:],X,atol=1e-7)
        np.testing.assert_allclose(np.hypot(x[:,zero],y[:,zero]),s,atol=1e-7)
        # Check the actual network outputs before the steep log-tail transform.
        mu0,var0=model(torch.tensor(np.vstack([X,X]),device=dev,dtype=torch.float32))
        with torch.no_grad():
            out0=model(torch.tensor(np.tile(X,(16,1)),device=dev,dtype=torch.float32))
        for lhs,rhs in zip((mu0,var0),out0):
            torch.testing.assert_close(lhs,rhs[:len(lhs)],atol=2e-4,rtol=1e-4)
        grid.err=max(getattr(grid,'err',0.),float(abs(ans[zero]-ref)))
    return ans

def run():
    observed()
    model=load('SafeBaseline')
    rows=[]
    for z,e,os,g,y in groups():
        q=grid(model,e,os,g,z.ds=='highD')
        ap,rc=measure(y,q) if y.any() else (np.nan,np.nan)
        rows.append((z.ds,z.r,z.e,z.f,ap,rc))
        if len(rows)%20==0:print(len(rows),flush=True)
    print('Maximum log-intensity batch discrepancy',grid.err,flush=True)
    pd.DataFrame(rows,columns='ds r e f gssm_ap gssm_recall'.split()).to_csv(out/'gssm_grid.csv',index=False)
    for name in ('inD','rounD','highD','exiD'):
        c,x,y,g=example(name)
        q=grid(model,c.obj,[c.cur[i] for i in c.ids],g,c.ds=='highD')
        np.save(here/'cache'/('gssm_'+name+'.npy'),q.reshape(len(y),len(x)))

if __name__=='__main__':run()
