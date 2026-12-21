"""Extra crossing maneuvers. A shortened lateral pulse keeps the following relation.
Kinematics use the same steering-rate envelope as the 2.4/2 baseline.
Both the action reference and a competing policy can select the added profiles.
"""
import numpy as np
import trial17,unseen17
from split17 import predict17,paths,B,comfort,order
from choice15c import choose15,positive
from hashlib import sha256
from pathlib import Path
import pandas as pd
import sys
DEST=Path(__file__).parent/'study/x21'
DEST.mkdir(exist_ok=True)
cmd=np.r_[B,B[4:12]]
mild=np.r_[comfort,np.zeros(8,bool)]
cost=.008*((cmd/6)**2+np.repeat([0.,.25,.25,1.,1.,1.,1.],4))
idx=np.r_[order,np.arange(20,28)]
def augmented(v,b,yaw,pend,angle,delay):
    X,Y,H=paths(v,b,yaw,pend,angle,delay)
    n=len(v)
    D=np.hypot(np.diff(X[:,:4],axis=2,prepend=0.),np.diff(Y[:,:4],axis=2,prepend=0.))
    speed=v.copy(); acc=b.copy()
    for i in range(delay):
        acc+=np.clip(pend[:,i]-acc,-.8,.8)
        speed=np.maximum(0,speed-.04*acc)
    # Short pulse; 44 ticks, R=1.75 m, peak rate*speed <= 3.55 m/s^2
    t=np.clip((np.arange(75)+1-delay)/44.,0.,1.)
    wave=np.where(t<1,np.sin(np.pi*t)**2,0.)
    h=angle[:,None,:75]+np.repeat([1.,-1.],4)[None,:,None]*np.minimum(.32,1.75/np.maximum(speed,1.))[:,None,None]*wave
    mid=(h+np.concatenate([np.broadcast_to(yaw[:,None,None],(n,8,1)),h[:,:,:-1]],2))*.5
    d=np.tile(D,(1,2,1))
    return tuple(np.concatenate((a,z),1) for a,z in zip((X,Y,H),((d*np.cos(mid)).cumsum(-1),(d*np.sin(mid)).cumsum(-1),h)))
def world(o,p,v,prefix):
    assert len(np.unique(abs(np.cos(o[:,-1,3,4]))>.70710678))==1
    F,e,h,w=predict17(o,tuple(x[:,:20] for x in p),v[:,:20],'renew',prefix)
    if (v[:,20:].any() and abs(np.cos(o[0,-1,3,4]))>.70710678):
        j=np.flatnonzero(v[:,20:].any(1))
        G,f,_,_=predict17(o[j],tuple(np.concatenate([x[j,:12],x[j,20:]],1) for x in p),v[j,:20],'renew',prefix[j])
        extra=np.ones((len(o),8));extra[j]=G[:,12:]
        edge=np.ones((len(o),e.shape[1],8,6));edge[j]=f[:,:,12:]
    else:
        extra=np.ones((len(o),8));edge=np.ones((len(o),e.shape[1],8,6))
    return np.c_[F,extra],np.concatenate((e,edge),2),h,w
def select(F,e,h,w,valid,pol):
    mode=pol.removeprefix('renew17')
    n=len(F);i=np.arange(n)
    valid=valid.copy()
    if e.shape[1]==16 or 'orig' in mode:valid[:,20:]=False
    # normalize tie order
    r=idx[choose15(F[:,idx],valid[:,idx],mild[None,idx],cost[None,idx],np.zeros(n,int),F*0,F*0,'solo')[1]]
    ef=e[i,:,r][:,:,None]
    scope=valid&(~(valid&mild&(F<=.05)).any(1)[:,None]|mild)
    ok=scope&(F<=F[i,r,None])&~((e[:,:,:,:3]>=1.)&(ef[:,:,:,:3]<1.)).any((1,3))
    N=(w[:,:,None]*np.minimum(e[:,:,:,3:],h[:,:,:,3:]).max(-1)).sum(1)
    d=(e[:,:,:,3:]-h[:,:,:,3:]).clip(min=0)
    P=(w[:,:,None]*d.max(-1)).sum(1)
    if 'alltail' in mode:P=positive(e,h,w,'tail')
    if 'meanall' in mode:P=positive(e,h,w,'all')
    if 'bgtail' in mode:P=positive(e,h,w,'bgtail')
    if 'clear' in mode:P=positive(e,h,w,'clearbg')
    if 'raw' in mode:N=(w[:,:,None]*e[:,:,:,3:].max(-1)).sum(1)
    if 'plain' in mode or 'raw' in mode:P=np.zeros_like(P)
    if 'direct' in mode:N=np.zeros_like(N)
    if 'strict' in mode:ok&=(F[i,r,None]<=.05)|(np.arange(F.shape[1])==r[:,None])
    val=F+cost+N+P
    k=idx[np.where(ok,val,np.inf)[:,idx].argmin(1)]
    if 'solo' in mode:k=r
    assert ok[i,k].all() and ok[i,r].all()
    return k,np.column_stack((r,r,F[i,r],F[i,k],N[i,r],N[i,k],P[i,k],P[i,r]))
def configure(module,memo):
    # Execute unmodified simulation dynamics, extending the number of candidates only.
    import inspect
    code=Path(__file__).with_name('trial17.py').read_text()
    if module==unseen17:code=unseen17.code
    src=code[code.index('def simulate('):code.index('def sample(')]
    assert src.count('np.arange(20)<4')==1
    src=src.replace('np.arange(20)<4','np.arange(28)<4').replace('B[k,None]','braking21[k,None]').replace('poses=paths(','poses=augmented(')
    env=dict(vars(module),braking21=cmd,augmented=augmented)
    def control(obs,poses,valid,pol,prefix):
        keys=[sha256(b''.join(p[i].tobytes() for p in [obs,prefix,valid,*poses])).digest() for i in range(len(obs))]
        j=np.array([i for i,k in enumerate(keys) if k not in memo],int)
        if len(j):
            pred=world(obs[j],tuple(t[j] for t in poses),valid[j],prefix[j])
            for a,i in enumerate(j):memo[keys[i]]=tuple(t[a] for t in pred)
        return select(*(np.stack(o) for o in zip(*(memo[k] for k in keys))),valid,pol)
    env['control17']=control
    exec(compile(src,'simulation21','exec'),env)
    return env['simulate']
def run(tag,kind,seed,n,modes):
    module=unseen17 if kind in ('aware','occluded') else trial17
    data=module.sample(kind,n,seed)
    def dest(m):return DEST/f'{tag}_{kind}_{seed}_{n}_{m}.csv'
    todo=[m for m in modes if not dest(m).exists()]
    if not todo:return
    result={m:[] for m in todo}
    memo={}
    env=configure(module,memo)
    for j in range(0,n,192):
        memo.clear()
        for m in todo:result[m].append(env(kind,data.iloc[j:j+192],'hold' if m=='hold' else 'renew17'+m))
        print(kind,j,len(memo),flush=True)
    y={}
    for m in todo:
        a=y[m]=pd.concat(result[m],ignore_index=True)
        assert (a.case==np.arange(n)).all()
        a.to_csv(dest(m),index=False)
    for m,a in y.items():
        ref=pd.read_csv(dest('solo'));h=pd.read_csv(dest('hold'))
        print('RESULT',kind,m,len(a),a.hit.sum(),a.ego.sum(),(a.ego&~ref.ego).sum(),a.bg.sum(),(a.bg&~h.hit).sum(),a.success.sum(),(a.changed>0).sum(),flush=True)
if __name__=='__main__':
    kinds=['restart','resume','aware','cross','occluded']
    for j,k in enumerate(kinds):
        if j%int(sys.argv[2])==int(sys.argv[1]):run('dev',k,531119+j*6,768,sys.argv[3:])
