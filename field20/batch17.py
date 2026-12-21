"""Cache predictions only for bit-identical queries within an initial-state batch."""
import trial17,unseen17,sys,time,os
from split17 import *
from hashlib import sha256
def run(group,kind,seed,count,modes,block=192):
    d=out/'x17'
    def path(m):return d/f'{group}_{kind}_{seed}_{count}_{m}.csv'
    module=unseen17 if kind in ('aware','occluded') else trial17
    data=module.sample(kind,count,seed)
    jobs=[m for m in modes if not path(m).exists()]
    if not jobs:return
    result={m:[] for m in jobs}
    for j in range(0,count,block):
        memo={}
        def control(obs,poses,valid,pol,prefix):
            # Original v15 rolling policy is included as a paired comparator
            keys=[sha256(b''.join(p[i].tobytes() for p in [obs,prefix,valid,*poses])).digest() for i in range(len(obs))]
            ix=np.array([i for i,k in enumerate(keys) if k not in memo],int)
            if len(ix):
                pred=predict17(obs[ix],tuple(t[ix] for t in poses),valid[ix],'renew',prefix[ix])
                for a,i in enumerate(ix):
                    memo[keys[i]]=tuple(t[a] for t in pred)
            F,e,a,w=[np.stack(o) for o in zip(*(memo[k] for k in keys))]
            if pol=='renew17previous':
                from choice15c import choose15,positive
                N=(w[:,:,None]*e[:,:,:,3:].max(-1)).sum(1)
                P=positive(e,a,w,'bgtail')
                cost=.008*((B/6)**2+np.repeat([0.,.25,.25,1.,1.],4))
                k,r=choose15(F[:,order],valid[:,order],comfort[None,order],cost[None,order],np.zeros(len(F),int),N[:,order],P[:,order],'freeexchange')
                k,r=order[k],order[r];i=np.arange(len(F))
                return k,np.column_stack((r,r,F[i,r],F[i,k],N[i,r],N[i,k],P[i,k],P[i,r]))
            return decide17(F,e,a,w,valid,pol)
        module.control17=control
        for pol in jobs:
            x=module.simulate(kind,data.iloc[j:j+block],pol)
            result[pol].append(x)
        print(group,kind,j,len(memo),flush=True)
    for pol in jobs:
        a=pd.concat(result[pol],ignore_index=True)
        assert np.array_equal(a.case,np.arange(count))
        a.to_csv(path(pol),index=False)
        h=pd.read_csv(path('hold')) if path('hold').exists() else None
        print(kind,pol,len(a),a.hit.sum(),a.ego.sum(),a.bg.sum(),(a.bg&~h.hit).sum() if h is not None else '?',a.success.sum(),flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5:])
