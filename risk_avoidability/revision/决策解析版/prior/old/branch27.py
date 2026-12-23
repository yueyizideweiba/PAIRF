"""Counterfactual harm with a protected no-contact set. Only observations, ego
proposals and previously queued commands can enter the decision function."""
from pathlib import Path
import os,sys,runpy,numpy as np
from experiments.solver.pairf_history import follower_evidence
from experiments.solver.pairf_reselection import upper_quarter
old=runpy.run_path(str(Path(os.environ['X'])/'queue26.py'))
s=old['s']
root=Path(__file__).resolve().parent
s.output=root/'results';s.output.mkdir(exist_ok=True)
_original=s.environment
def environment(kind,warm):
    if os.environ.get('FIXED','1')=='0':return _original(kind,warm)
    # In this arm, a crossing vehicle evaluates the intersection at y=0. E's
    # lateral position is unavailable as a proxy for where R's lane is located.
    import types
    mod,k,env=_original(kind,warm)
    raw=getattr(mod,'code',Path(s.trial17.__file__).read_text())
    assert raw.count('dc=y[:,0]-y[:,3]')==1
    import inspect
    source=inspect.getsource(_original).replace("src=src[src.index('def simulate(')", "src=src.replace('dc=y[:,0]-y[:,3]','dc=-y[:,3]')\n    src=src[src.index('def simulate(')")
    fresh=vars(s).copy();exec(source,fresh)
    return fresh['environment'](kind,warm)
s.environment=environment
import ctypes
buf=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib=ctypes.CDLL(str(root/'lib27.so'))
lib.paired.argtypes=[ctypes.c_int,ctypes.c_int,buf,buf,buf,buf,buf]
lib.paired.restype=None
def rollout(hist,ps,lag,good):
    n=len(hist);z=np.zeros((n,60,29,7))
    assert np.all((lag>=0)&(lag<=31))
    lib.paired(n,hist.shape[1]-41,*[np.ascontiguousarray(t,'d') for t in [hist,np.stack(ps,2),lag,good,z]])
    w=z[:,:,0,0]
    assert np.isfinite(z).all() and (w.sum(1)>0).all()
    return z[:,:,:28,1:],z[:,:,28:,1:],w/w.sum(1,keepdims=True)
def metrics(u,h,w,ok,r):
    own=u[:,:,:,:3];bg=u[:,:,:,3:];bh=h[:,:,:,3:];ids=np.arange(len(ok))
    act=((np.where(ok[:,None,:,None],bg,-np.inf).max(2)-np.where(ok[:,None,:,None],bg,np.inf).min(2))>1e-9)[:,:,None,:]
    D=(bg*act).max(-1);C=(np.minimum(bg,bh)*act).max(-1)
    P=(np.maximum(0,bg-bh)*act).max(-1)
    # Probability of changing a contact-free baseline scenario into one with a new contact.
    clear=(h.max(-1)<1.)
    event=(D==1.)&clear
    def mean(x):return (w[:,:,None]*x).sum(1)
    return dict(direct=mean(D),worst=upper_quarter(D,w),drop=mean(C),tail=mean(C)+upper_quarter(P,w),harm=mean(event),risk=mean(D==1),inc=mean(P),active=act.any((1,2,3)))
def rank(m,fe,ok,r,key):
    rows=np.arange(len(r));eligible=ok.copy()
    if key in ('pair','raw','diff','evt','soft'):
        score=m['direct']
        harm=m[dict(pair='harm',raw='risk',diff='inc',evt='harm',soft='harm')[key]]
        if key=='evt': score=m['drop']
        if key=='soft':score=score+harm
        else: eligible &= harm<=np.where(ok,harm,np.inf).min(1)[:,None]+1.e-10
    else:score=m[key]
    pick=s.idx[np.where(eligible,fe+s.cost+score,np.inf)[:,s.idx].argmin(1)]
    return np.where(m['active'],pick,r)
def control_factory(warm,mem):
    assert warm
    def choose(obs,poses,valid,pol,prefix):
        tag=pol.removeprefix('renew17')
        keys=[s.sha256(b''.join(p[i].tobytes() for p in [obs,prefix,valid,*poses])).digest() for i in range(len(obs))]
        todo=np.array([i for i,key in enumerate(keys) if key not in mem],int)
        if len(todo):
            j=todo;o=obs[j];ps=tuple(t[j] for t in poses);v=valid[j];hist=prefix[j]
            F,e,h,w=s.a.world(o,ps,v,hist[:,40:])
            F=F.clip(0,1);ev=follower_evidence(hist);i=np.arange(len(j))
            z=s.reselect(F,e,h,w,v,s.mild,s.cost,np.arange(28)>=4,priority=s.idx)
            r=z.ego;ok=z.eligible.copy()
            # Keep the braking decision and direction on an unconfirmed driver.
            # Verify rear separation until end of episode, including after the turn.
            other=~ev.accepted
            col=np.arange(28)[None,:]
            lateral=(col>=4)&(r[:,None]>=4)&(col%4==r[:,None]%4)&((col//4)%2==(r[:,None]//4)%2)
            t=(hist.shape[1]-41)*.04
            sx=hist[:,-1,0,0]-hist[:,-1,2,0];vr=hist[:,-1,2,2];ve=hist[:,-1,0,2]
            tail=(vr<=ve)&(sx>5.0)&(r%4==0)
            # Rear can accelerate at 2 m/s^2 to observed free speed.
            free=np.maximum(hist[:,0,2,2],vr);T=5.-t
            tf=np.minimum(T,np.maximum(0.,free-vr)/2.)
            ub=vr*tf+tf**2+(T-tf)*free
            end=ps[0][:,:,-1]+(ps[0][:,:,-1]-ps[0][:,:,-2])/.04*(T-3.)
            protect=(sx[:,None]+end-ub[:,None]>5.0)
            ok[other] &= ((lateral|((col%4<=1)&(col<4)&(r[:,None]>=4)))&protect)[other]
            # Stay on straight or steering trajectories whose longitudinal forecast clears
            # a follower over the whole remaining observation, with no secondary brake assumption.
            ok[other & (r==0)] = False
            ok[i,r]=True
            action={key:r.copy() for key in ['ref','queue','drop','direct','worst','tail','pair','raw','diff','soft','evt']}
            ids=np.flatnonzero(ok.sum(1)>1)
            if len(ids):
                lag=np.where((ev.lag_ticks>=0)&(ev.lag_ticks<=31),ev.lag_ticks,18)
                u,hh,y=rollout(hist[ids],tuple(t[ids] for t in ps),lag[ids],ev.accepted[ids])
                q=r[ids];ix=np.arange(len(q));own=u[:,:,:,:3]
                anchor=own[ix,:,q][:,:,None,:]
                mask=ok[ids]&~(((own==1)&(anchor<1))|((own>.4)&(anchor<=.4))).any((1,3))
                assert mask[ix,q].all()
                m=metrics(u,hh,y,mask,q)
                for key in action.keys()-{'ref','queue'}:
                    action[key][ids]=rank(m,F[ids],mask,q,key)
                action['queue']=np.where(ev.accepted,action['tail'],r)
            for l,k in enumerate(j):
                mem[keys[k]]={key:(pick[l],r[l],F[l,r[l]],F[l,pick[l]]) for key,pick in action.items()}
        kk,rr,s0,s1=np.array([mem[k][tag] for k in keys]).T
        return kk.astype(int),np.column_stack([rr,rr,s0,s1,np.zeros((len(kk),4))])
    return choose
s.closure=control_factory
if __name__=='__main__':
    tag,part,parts,n,seed,*pol=sys.argv[1:]
    for j,k in enumerate((s.SHIFT+s.NEW+s.BASE)[:int(os.environ.get('KINDS','18'))]):
        if j%int(parts)==int(part) and not (s.output/f'{tag}_{k}.csv.gz').exists():
            s.run(tag,k,int(seed)+761*j,int(n),True,pol or 'hold ref queue drop direct worst tail pair raw diff'.split())
