"""Each pixel is a hypothetical starting pose. No filtering of likelihoods."""
from core import *
from art import data
dims={'inD':(29,21,0,-4),'rounD':(45,32,-2,12),'highD':(47,31,-1,5),'exiD':(49,32,6,0),'transfer':(36,24,0,0),'switch':(36,24,0,0)}
def config(c,**kw):
    return inputs([c.obj]*len(c.ids),[c.cur[i] for i in c.ids],[c.pred[i] for i in c.ids],**kw)
def reduce_scores(q):
    r=expand(q).transpose(1,2,0,3)
    W=(1-np.prod(1-r,axis=2)).max(0)
    G=(r-r[:,:1]).max((0,2))
    O=1-np.prod(1-q[:,7],axis=0)
    B=W[0]; C=W[:2].min(0); E=W.min(0); H=np.where(G<=.02,W,np.inf).min(0)
    assert np.all(E<=C) and np.all(C<=B) and np.all(E<=H) and np.all(H<=B)
    return np.stack([O,B,C,E,H,B-H])
def overlap(c,R,g):
    out=np.zeros(len(g),bool)
    w,_,l=np.array(c.obj.dimensions)/2
    for i in c.ids:
        s=c.cur[i]
        d=(s.position-c.center)@R-g
        u,_,v=np.array(s.dimensions)/2
        a=np.array([np.sin(s.yaw),np.cos(s.yaw)])@R
        C,D=abs(a)
        out|=(abs(d[:,0])<=l+C*v+D*u)&(abs(d[:,1])<=w+D*v+C*u)&(abs(d@a)<=v+C*l+D*w)&(abs(d@[-a[1],a[0]])<=u+C*w+D*l)
    return out
def make(k,dt=.25):
    c=data(k); hx,hz,dx,dz=dims[k]
    xx,zz=np.meshgrid(np.arange(-hx,hx+dt/2,dt)+dx,np.arange(-hz,hz+dt/2,dt)+dz)
    s,R=config(c,static=True)
    g=np.stack([xx,zz],-1).reshape(-1,2)@R[0]
    mask=overlap(c,R[0],g)
    vals=np.hstack([reduce_scores(quadrature(s,b).clip(0,1)) for b in np.array_split(g,1+len(g)//8000)])
    zero=np.argmin((g**2).sum(1))
    assert np.allclose(g[zero],0) and not mask[zero]
    raw=vals[:,zero]
    print(k,'at ego',raw,'>0.5',(vals[:,~mask]>.5).mean(1),'overlap',mask.mean(),flush=True)
    np.savez_compressed(cache/('field_'+k+'.npz'),x=xx[0]+c.center[0],z=zz[:,0]+c.center[1],scores=vals.reshape(-1,*xx.shape),mask=mask.reshape(xx.shape),raw=raw)
if __name__=='__main__':
    for k in dims:make(k)
