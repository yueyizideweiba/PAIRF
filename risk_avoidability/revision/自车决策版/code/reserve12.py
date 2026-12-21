"""Held-out environment. Latent per-scene hesitation time, desired headway, reaction, repeat decision and follower perception.
Only the environment sees these parameters. The paired variants differ only in rear driver awareness.
"""
from pathlib import Path
code=Path(__file__).with_name('traffic12.py').read_text()
code=code.replace("'timid','signal'","'timid','signal','occluded','aware'")
marker='        aa=np.where('
assert code.count(marker)==1
code=code.replace(marker,'''        if kind in ('occluded','aware'):
            te=de/np.maximum(.5,speed);tc=dc/np.maximum(.5,w[:,3])
            # Commit when clear for long enough, otherwise creep toward the edge.
            # Crossing driver re-evaluates priority after observing the ego, rather than committing forever.
            go=np.where((t<p.wait)&(dc>3.3)&(de>0),False,((de<-4)|(dc<3.3)|(te>tc+p.gap)|(speed<2.5)))
            go|=(dc>=6)&(te+p.gap<tc)
            slow=np.maximum(-p.limit,-w[:,3]**2/(2*np.maximum(.3,dc-3.15)))
            react[j,:,1]=np.where(go,np.clip((p.cross_v-w[:,3])/.6,0,p.accel),
                                   np.where((tc<2.7)&(te<tc+p.gap+.4),slow,0.))
            if kind=='aware':
                dx=x[:,3]-x[:,2];dy=-y[:,3]
                tr=dx/np.maximum(.5,v[:,2])
                # Recheck the gap even after beginning to yield.
                sighted=((abs(y[:,0])>1.3)|(dx<24)|(t>p.wait+.5))
                danger=sighted&(dx>0)&(tr<p.sight)&(dy>-3.2)&(w[:,3]>.4)&(abs(tr-dy/np.maximum(.4,w[:,3]))<p.margin)
                react[j,:,0]=np.where(danger,np.minimum(react[j,:,0],-np.minimum(p.limit,v[:,2]**2/(2*np.maximum(.3,dx-3.8)))),react[j,:,0])
        aa=np.where(''')
code=code.replace('    return d\ndef job','''    rnd=np.random.default_rng(seed+22)
    for key,lo,hi in [('wait',.2,1.75),('gap',.2,1.65),('limit',3.5,6),('accel',1.2,3),('sight',1.5,3.1),('margin',.4,1.2),('lag',.12,1.24)]:
        d[key]=rnd.uniform(lo,hi,n)
    return d
def job''')
exec(compile(code,'independent_drivers','exec'))
