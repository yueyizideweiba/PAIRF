"""Before changing a plan, screen whether the crossing vehicle can still
stop outside the conflict zone and conservatively bound the following vehicle.
The bound on the follower uses the initial observed cruise as a speed cap.
Only warranted in this simulation. No latent response class is queried."""
import sys,numpy as np
import dominance27 as guards
import corridor27 as c
b=c.b
def admissible(prefix,ps):
    # A crossing car whose y-front would enter even if it braked at 6 m/s^2.
    # 3.225 m = E half-width + C half-length along the crossing axis.
    obs=prefix[:,-1];cy=obs[:,3,1];cw=obs[:,3,3]
    committed=(cy<3.225)&(cy+cw**2/12.>=-3.225)
    # Protect against braking more heavily at the next replan. Bound ego's
    # progress under 6 m/s^2 from the earliest response to the next command.
    left=5.-.04*(prefix.shape[1]-41)
    T=np.minimum(left,np.arange(1,126)*.04)
    n=28
    initial=obs[:,0,0]-obs[:,2,0]
    vf=prefix[:,:,2,2].max(1)
    rear=vf[:,None]*T[None,:]
    step=27 # 1.12 s including queued commands and decision interval
    speed=(ps[0][:,:,step]-ps[0][:,:,step-1])/.04
    tau=np.minimum(np.maximum(T[None,None,:]-1.12,0),np.maximum(0.,speed[:,:,None])/6.)
    path=ps[0][:,:,step,None]+np.maximum(speed[:,:,None],0.)*tau-3.*tau*tau
    path[:,:,:step+1]=ps[0][:,:,:step+1]
    # Bound x motion even if a future steering command reaches 0.32 rad.
    path[:,:,step+1:]=ps[0][:,:,step,None]+np.cos(.32)*(path[:,:,step+1:]-ps[0][:,:,step,None])
    margin=initial[:,None,None]+path-rear[:,None,:]-(2.3+np.hypot(2.3,.925))-.30
    return committed[:,None] & ((margin>0)|(np.arange(1,126)[None,None,:]*.04>left+.00001)).all(2)
def init():
    import inspect
    b.metrics=guards.comparisons
    b.rank=guards.admissible
    c.aligned_nominal_model()
    src=inspect.getsource(b.control_factory)
    start=src.index('            col=np.arange')
    end=src.index('            ok[i,r]=True')
    src=src[:start]+'''            # Keep the sign and brake tier, unless r is straight, where
            # only a mild longitudinal increase is permitted by the base.
            col=np.arange(28)[None,:];rr=r[:,None]
            shape=((rr<4)&(col<4))|((rr>=4)&(col>=4)&((rr//4)%2==(col//4)%2)&(col%4==rr%4))
            ok &= admissible(hist,ps)&shape
'''+src[end:]
    ns=dict(vars(b),admissible=admissible)
    exec(compile(src,'approach-shield','exec'),ns)
    b.s.closure=ns['control_factory']
if __name__=='__main__':
    init()
    tag,part,parts,n,seed,*modes=sys.argv[1:]
    for j,k in enumerate(c.KINDS[:8]):
        if j%int(parts)==int(part):
            b.s.run(tag,k,int(seed)+761*j,int(n),True,modes)
