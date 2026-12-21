"""Town10HD brake-only adaptation. State is the lane coordinate of each vehicle.
Arrays order E (ego), F (stopped), R (following E), T (following R)."""
import numpy as np
from ego_priority import select
dt=.05
length=4.79178
DELAYS=np.array([[.3,.6],[.4,.8],[.5,1.],[.6,1.2]])
BRAKES=np.repeat([1.,1.5,2.,2.5,3.,3.5,4.],3);BRAKES=np.r_[0.,BRAKES]
LAG=np.r_[0.,np.tile([0.,.3,.6],7)]
def follow(g,gv,dv,br):
    return np.clip(.95*br+.35*dv+.04*(gv-g),0.,4.)
def planner(history,nominal,mode):
    if mode=='coast':return 0,{}
    # Reaction branches with separate delays for the first and second followers.
    h=np.asarray(history)
    lags=np.rint(DELAYS/.1).astype(int)
    n=len(BRAKES)
    prev=h[0:len(h):2][-13:]
    s=np.zeros((13+50,len(lags),n,3,4))
    s[:13]=np.pad(prev,((13-len(prev),0),(0,0),(0,0)),mode='edge')[:,None,None,:,:]
    r=np.arange(len(lags))[:,None]
    e=np.array([0,2])
    f=np.array([2,3])
    for j in range(13,63):
        p,v,b=s[j-1].transpose(2,0,1,3)
        m=s[j-1-lags,r]
        q,w,u=m.transpose(3,0,2,1,4)
        z=np.arange(2)
        g=q[:,:,z,e]-q[:,:,z,f]-length
        dv=w[:,:,z,f]-w[:,:,z,e]
        a=follow(g,nominal,dv,u[:,:,z,e])
        bnew=s[j,:,:,2]
        bnew[:,:,0]=BRAKES*((j-13)*.1>=LAG)
        bnew[:,:,2:]=a
        vnew=s[j,:,:,1]=np.maximum(0,v-bnew*.1)
        s[j,:,:,0]=p+.05*(v+vnew)
    x=s[13:,:,:,0]
    d=x[:,:,:,[1,0,0,1,1,2]]-x[:,:,:,[0,2,3,2,3,3]]-length
    g=d.min(0)
    sc=(.5*(g<=0)+.5*np.clip(1.-g/1.5,0.,1.))[None]
    F=sc[:,:,:,:3].max(-1).mean(1)
    k,r,N,P=select(F,np.ones_like(F,bool),BRAKES<=2,.008*(np.maximum(0.,x[-1,0,0,0]-x[-1,0,:,0]))+0.0001*BRAKES**2,np.array([0]),sc,sc[:,:,:1],np.full((1,len(lags)),1./len(lags)),include_increment=mode!='noP')
    if mode=='ego':k=r
    return float(BRAKES[k[0]]*(LAG[k[0]]==0.)),dict(k=int(k[0]),r=int(r[0]),F=F[0].tolist(),N=N[0].tolist(),P=P[0].tolist())
