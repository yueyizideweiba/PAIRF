"""Decide once, before intervention, whether longitudinal re-selection is
credible. Pair complete rolls, never splice trajectories after actions differ."""
import numpy as np
def intervention(prefix):
    # 41 measurements, 1.6 s over 40 intervals. The 0.15 threshold is
    # inherited from follower_evidence. Do not assume instantaneous braking
    # is repeated if the follower is already responding during approach.
    x=np.asarray(prefix)
    if x.shape[1:]!=(41,4,5):raise ValueError(x.shape)
    a=np.diff(x[:,:,2,2],axis=1)/.04
    return np.isfinite(x).all((1,2,3))&(np.abs(a).max(axis=1)<=.15)

def protected(choose,ego):
    def policy(obs,poses,valid,pol,prefix):
        active=intervention(prefix[:,:41])
        if pol=='renew17ref':return ego(obs,poses,valid,'renew17ref',prefix)
        a,b=choose(obs,poses,valid,pol,prefix)
        x,y=ego(obs,poses,valid,'renew17ref',prefix)
        return np.where(active,a,x), np.where(active[:,None],b,y)
    return policy

if __name__=='__main__':
    import sys,pandas as pd
    from corridor27 import KINDS,b
    from stats27 import read,base
    from paired27 import variants
    outputs=[];stats=[]
    for tag in sys.argv[1:]:
        d=read(tag)
        keys=['kind','seed','case']
        ref=d[d['mode']=='ref'].set_index(keys).sort_index()
        assert len(ref) in (4608,9216,13824)
        keep=[]
        for j,kind in enumerate(KINDS[:8]):
            mod,k,env=b.s.environment(kind,True)
            f=d[(d.kind==kind)&(d['mode']=='ref')]
            assert f.seed.nunique()==1
            sample=mod.sample(k,len(f),int(f.seed.iloc[0]))
            p=b.s.trial17.S(**{f:v.to_numpy() for f,v in sample.items()})
            pre=np.stack(b.s.warmup(p,env['law'])[1],axis=1)
            keep.append(pd.DataFrame(dict(kind=kind,seed=int(f.seed.iloc[0]),case=sample.case,active=intervention(pre))))
        z=pd.concat(keep).set_index(keys).sort_index();assert z.index.equals(ref.index)
        z.reset_index().to_csv(base/(tag+'_approach.csv.gz'),index=False)
        for key,rows in d.groupby('mode'):
            if key=='hold':continue
            v=rows.set_index(keys).sort_index();assert v.index.equals(ref.index)
            final=v.where(z.active,ref,axis=0)
            final['variant']=variants[key];final['cohort']=tag
            final['active']=z.active
            outputs.append(final.reset_index())
    all_data=pd.concat(outputs)
    all_data.to_csv(base/('approach_'+sys.argv[-1]+'.csv.gz'),index=False)
    for (tag,v),q in all_data.groupby(['cohort','variant']):
        m=dict(cohort=tag,variant=v,n=len(q))
        for col in 'active override hit ego new added saved bg success'.split():m[col]=int(q[col].sum())
        stats.append(m)
    df=pd.DataFrame(stats)
    df.to_csv(base/('approach_'+sys.argv[-1]+'.csv'),index=False)
    print(df.to_string(index=False))
