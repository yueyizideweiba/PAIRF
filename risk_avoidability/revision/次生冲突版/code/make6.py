from pathlib import Path
s=Path('solver5.py').read_text().replace("elif 'sum' in pol:",'''elif 'guard' in pol:
        # Maintain the direct tier, bound direct regret. Do not intervene for a constant background risk.
        i=np.arange(len(F))
        cap=F[i,direct,None]
        allowed=valid&(F<=np.where(cap<=.05,np.minimum(.05,cap+.02),cap+.02))
        day=(valid&comfort&(F<=.05)).any(1)
        allowed &= (~day[:,None]|comfort)
        if 'raw' in pol: S=G
        elif 'inc' in pol:S=P
        else:S=G+P
        value=F+D+S+.008*effort
        best=order[np.where(allowed,value,np.inf)[:,order].argmin(1)]
        switch=(value[i,best]+.02<value[i,direct])&(S[i,best]+.02<S[i,direct])
        k=np.where(switch,best,direct)
        assert allowed[i,k].all()
    elif 'sum' in pol:''')
# When k=0 is already under budget, it stays admissible, including zero.
Path('solver6.py').write_text(s)
s=Path('traffic5.py').read_text().replace('from solver5','from solver6').replace("'hesitate','yieldlate'","'hesitate','yieldlate','timid','signal'").replace("        aa=np.where",'''        if kind=="timid":
            # Interrupted approach, resumption time varies with visibility and distance to the conflict area.
            react[j,:,1]=np.where((dc>4)&(t<.55+.8*p.lag),-3.,np.clip((p.cross_v-w[:,3])/.75,0.,1.7))
        if kind=="signal":
            # Yield when the ego is still approaching, release after its speed drops below 70%.
            react[j,:,1]=np.where((dc>2.8)&(de>-3)&(speed>.7*p.speed)&(de/np.maximum(1.,speed)<2.),-4.,np.clip((p.cross_v-w[:,3])/.6,0.,2.4))
        aa=np.where''')
Path('traffic6.py').write_text(s)
