"""Held-out gap acceptance model. One irreversible commitment to cross or to wait.
An optional follower reacts to the crossing car too. Only the simulator sees these rules."""
from pathlib import Path
code=Path(__file__).with_name('traffic8.py').read_text()
code=code.replace("'timid','signal'","'timid','signal','accept','alert'")
marker="        aa=np.where("
assert code.count(marker)==1
code=code.replace(marker,'''        if kind in ('accept','alert'):
            ty=dc/np.maximum(w[:,3],.5)
            te=de/np.maximum(speed,.5)
            safe_gap=p.caution
            # Driver decides on approach. No latent initial ego speed or future information.
            go |= ((te>ty+safe_gap)|(de<-4.)|(dc<3.6))&live
            slow=np.maximum(-5.,-w[:,3]**2/(2*np.maximum(.1,dc-3.5)))
            react[j,:,1]=np.where(go,np.clip((p.cross_v-w[:,3])/.7,0.,2.25),np.where(ty<2.2,slow,0.))
            if kind=='alert':
                dx=x[:,3]-x[:,2];dy=-y[:,3]
                ta=dx/np.maximum(1.,v[:,2])
                near=(dx>0)&(ta<2.2)&(w[:,3]>.3)&(dy>-3.225)&(np.abs(ta-dy/np.maximum(.3,w[:,3]))<.8)
                react[j,:,0]=np.where(near,np.minimum(react[j,:,0],-np.minimum(5.,v[:,2]**2/(2*np.maximum(.1,dx-4.)))),react[j,:,0])
        aa=np.where(''')
code=code.replace('    return d\ndef job','    d["caution"]=np.random.default_rng(seed+708).uniform(.35,1.5,n)\n    return d\ndef job')
if __name__=='__main__':
    import sys
    if sys.argv[5] in ('node','guard','guardraw','pair'):code=code.replace('from stress8 import','from solver6 import')
exec(compile(code,'gap_acceptance','exec'))
