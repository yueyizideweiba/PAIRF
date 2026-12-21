from pathlib import Path
root=Path(__file__).parent
s=(root/'traffic14r.py').read_text()
s=s.replace("'timid','signal'","'timid','signal','restart'")
s=s.replace("        aa=np.where(",'''        if kind=="restart":
            # Unknown to the planner: the driver waits for a gap. Once committed, an
            # observed acceleration by the following car can still trigger a second yield.
            optimistic=de/np.maximum(speed,.5)>dc/np.maximum(w[:,3],.5)+p.gap
            go |= live & ((de<-3.5)|(t>p.wait)&(optimistic|(speed<1.5)))
            dr=p.cx-x[:,2]
            danger=(dr>0)&(dr/np.maximum(v[:,2],.5)<dc/np.maximum(w[:,3],.5)+p.gap)&(dr/np.maximum(v[:,2],.5)<2.4)
            slow=np.maximum(-p.limit,-w[:,3]**2/np.maximum(.25,2*(dc-3.5)))
            react[j,:,1]=np.where((dc>3.5)&(~go|danger),slow,np.clip((p.cross_v-w[:,3])/.6,0.,2.6))
        aa=np.where(''')
s=s.replace('    return d\ndef job','''    if kind=='restart':
        rng=np.random.default_rng(seed+201)
        d['gap']=rng.uniform(.2,1.2,n)
        d['wait']=rng.uniform(.15,1.8,n)
        d['limit']=rng.uniform(3.5,6.,n)
    return d
def job''')
(root/'challenge14.py').write_text(s)
s=(root/'model14.py').read_text().replace('def score(obs,poses):','def score(obs,poses,pol):').replace('F=.7*E+.15*(pred[0]+pred[2])','''alpha={'a40':.4,'a100':1.}.get(pol,.7)
    if pol in ('v10','v50','short','long'):
        if pol in ('short','long'):
            edge[:,(1 if pol=='short' else 0)::2,:,0]=0.
        else:
            v=.1 if pol=='v10' else .5
            edge[cut,:8,:,0]*=(1-v)/.7
            edge[cut,8:,:,0]*=v/.3
        edge[:,:,:,0]/=edge[:,:,:,0].sum(1,keepdims=True)
        E=(edge[:,:,:,1:4].max(-1)*edge[:,:,:,0]).sum(1)
    F=alpha*E+.5*(1-alpha)*(pred[0]+pred[2])''').replace('=score(obs,poses)','=score(obs,poses,pol)').replace('edge[:,:,0,0],pol)','edge[:,:,0,0],pol,cap={"cap0":0.,"cap4":.04}.get(pol,.02))')
(root/'weigh14.py').write_text(s)
(root/'var14.py').write_text((root/'traffic14r.py').read_text().replace('model14r','weigh14'))
