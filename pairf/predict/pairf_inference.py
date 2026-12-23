"""Score a batch using observations only. No measured future or replay outcomes are arguments."""
import numpy as np
from scipy.special import expit,softmax
from replay import state, m, predict, quadrature, plan

def decide(*, eg, target, idx, x, msk, R, pos, v, social, direction, gate, area,
           mode='axis', seed=37, mu=.72, brake_cap=6., lateral_cap=3.5, **choice):
    """
    eg/target = x,y,yaw,width,length,vx,vy. idx maps targets to the start.
    Features come from prepare.encode. gate determines whether to apply road filtering
    to each forecast. A start with no valid straight rollout is outside this protocol
    and is marked -1. A start with no targets has zero risk.
    """
    eg,target,idx=np.asarray(eg),np.asarray(target),np.asarray(idx)
    if not 1<=len(eg)<=24 or idx.ndim!=1 or len(idx)!=len(target):
        raise ValueError('use batches of 1 to 24 starts, one index per target')
    if idx.size and (not np.issubdtype(idx.dtype,np.integer) or idx.min()<0 or idx.max()>=len(eg) or (np.diff(idx)<0).any()):
        raise ValueError('target indices must be sorted and in range')
    if idx.size:
        gate=np.asarray(gate,dtype=bool)
        if gate.shape!=(len(idx),) or any(len(v0)!=len(idx) for v0 in (x,msk,R,pos,v,social,direction)):
            raise ValueError('supply one feature row and road gate per target')
    ego=state(eg); pose=m.poses(ego)
    road,_=m.road_test(ego,pose,area)
    scores={k:np.zeros((len(eg),20)) for k in ('w','wp','h','hp')}
    if len(idx):
        inp=dict(x=x,m=msk,R=R,pos=pos,v=v,social=social,direction=direction)
        _,xy,d,l,u,_,p=predict(inp,area,mode,seed)
        p[~gate,:-1]=(softmax(l,axis=1)*(1-expit(u[:,None])))[~gate]
        cov=(R[:,None,None]*(d[...,None,:]/1.644854)**2)@R[:,None,None].swapaxes(-1,-2)
        preds=zip(xy,cov[..., [0,0,1],[0,1,1]],p)
        parts=[(ego[i],obj,pred,None,0) for i,obj,pred in zip(idx,state(target),preds)]
        q,sat=m.transformed(parts,pose,idx)
        assert sat is None
        starts,cuts=np.unique(idx,return_index=True)
        for suffix in ['','p']:
            if suffix:
                q[...,7:11]+=.30
                q[...,12:15]+=.30
            z,h=[a[...,0].clip(0,1).reshape(-1,2,20)
                 for a in quadrature(q,[[0.,0.]],256,transitions=True)]
            scores['w'+suffix][starts]=(1-np.multiply.reduceat(1-z,cuts,axis=0)).max(1)
            scores['h'+suffix][starts]=np.maximum.reduceat(h,cuts,axis=0).max(1)
    ok=road[:,0]
    result={k:np.full(len(eg),-1,dtype=int) for k in ('selected','reference','grade')}
    result.update(scores,road=road,valid=ok)
    if ok.any():
        targets={k:np.broadcast_to(value,(len(eg),))[ok]
                 for k,value in [('mu',mu),('brake_cap',brake_cap),('lateral_cap',lateral_cap)]}
        decision=plan(np.linalg.norm(eg[ok,5:],axis=-1),road[ok],**{k:z[ok] for k,z in scores.items()},**targets,**choice)
        for k in ['selected','reference','grade']:
            result[k][ok]=getattr(decision,k)
    return result
