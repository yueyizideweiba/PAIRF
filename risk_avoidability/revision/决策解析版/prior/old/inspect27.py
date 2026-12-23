"""Re-run every forward/strict gate case that changed contact outcome."""
import numpy as np
import pandas as pd
import forward27 as m
from stats27 import read,base
m.init()
s=m.b.s
x=read('forward');keys=['kind','case']
r=x[x['mode']=='ref'].set_index(keys);a=x[x['mode']=='pair'].set_index(keys)
rows=[]
for kind,case in r.index[(r.hit!=a.hit)|(r.new!=a.new)|(r.ego!=a.ego)]:
    mod,k,env=s.environment(kind,True)
    seed=int(r.loc[(kind,case),'seed'])
    data=mod.sample(k,1152,seed)
    group=data[data.case==case]
    assert len(group)==1
    env['control17']=s.closure(True,{})
    v={}
    for name,q in [('ref',r),('pair',a)]:
        trace,log=env['simulate'](k,group,'renew17'+name,save=True)
        t=trace[0]
        z=q.loc[(kind,case)]
        hits=np.flatnonzero((s.trial17.contacts(t)<=0).any(-1))
        assert bool(len(hits))==z.hit
        if len(hits):assert hits[0]==z.stop
        v[name]=(t,log,z)
    t,l,z=v['pair'];t0,l0,z0=v['ref']
    j=int(np.flatnonzero(l[:,2]!=l[:,4])[0])
    step=int(l[j,1])
    assert (t[:step+1]==t0[:step+1]).all()
    assert int(l[j,4])==int(l0[j,2])
    e,f,rear,c=t[step]
    def event(q):
        return ' '.join(n for n,i in zip('EF ER EC FR FC RC'.split(),['front','rear','other','FR','FC','RC']) if q[i]) or 'clear'
    rows.append(dict(kind=kind,case=case,seed=seed,first_divergence=step*.04,nominal=int(l[j,4]),selected=int(l[j,2]),reference_score=l[j,5],candidate_score=l[j,6],rear_gap=e[0]-rear[0]-4.6,to_crossing=c[0]-e[0],cross_y=c[1],ref_event=event(z0),ref_t=z0.stop*.04 if z0.hit else None,pair_event=event(z),pair_t=z.stop*.04 if z.hit else None,added_ego=bool(z.added),added_new=bool(z.new and not z0.new)))
out=pd.DataFrame(rows)
out.to_csv(base/'forward_changes.csv',index=False)
print(out.to_string(index=False))
