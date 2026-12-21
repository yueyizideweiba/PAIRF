import action21 as a
from refit21 import *
# Same peak (3.8 m/s^2) for the lane-retaining shift as for standard steering.
# For near-stop speeds retain the 0.32-rad yaw cap.
def pulse(v,b,yaw,pend,angle,delay):
    X,Y,H=paths(v,b,yaw,pend,angle,delay)
    n=len(v)
    D=np.hypot(np.diff(X[:,:4],axis=2,prepend=0.),np.diff(Y[:,:4],axis=2,prepend=0.))
    speed=v.copy(); acc=b.copy()
    for i in range(delay):
        acc+=np.clip(pend[:,i]-acc,-.8,.8)
        speed=np.maximum(0,speed-.04*acc)
    # triangular lateral speed profile with rounded corners and finite lateral acceleration
    t=np.maximum((np.arange(75)+1-delay)*.04,0.)
    span=1.40
    wave=np.maximum(0,1-np.abs(t*2/span-1))
    h=angle[:,None,:75]+np.repeat([1.,-1.],4)[None,:,None]*np.minimum(.32,(1.80*2/span)/np.maximum(speed,1.))[:,None,None]*wave
    mid=(h+np.concatenate([np.broadcast_to(yaw[:,None,None],(n,8,1)),h[:,:,:-1]],2))*.5
    d=np.tile(D,(1,2,1))
    return tuple(np.concatenate((x,z),1) for x,z in zip((X,Y,H),((d*np.cos(mid)).cumsum(-1),(d*np.sin(mid)).cumsum(-1),h)))
a.augmented=pulse
if __name__=='__main__':
    for j,k in enumerate(['restart','resume','aware','cross','occluded']):
        if j%int(sys.argv[2])==int(sys.argv[1]):run('pulse',k,1931119+j*6,1152,sys.argv[3:])
