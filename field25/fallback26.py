"""Exploratory lateral intervention for unconfirmed driver models.
For a follower not yet identified, do not introduce a new longitudinal
command, do not delay steering and do not reverse the direction of steering.
Use paired scores only for lateral alternatives, robust to a coasting rear
during the remaining 3 s maneuver, and recheck the normal ego constraints.
"""
import study25 as s,sys,numpy as np
import runpy
from pathlib import Path
from experiments.solver.pairf_history import follower_evidence
base=runpy.run_path(str(Path(__file__).with_name('queue26.py')))
s.prev.compatible=lambda x:follower_evidence(x).accepted
def control_factory(warm,mem):
    predict=base['control_factory'](warm,mem)
    def control(obs,poses,valid,pol,prefix):
        tag=pol.removeprefix('renew17')
        if tag=='ref':return predict(obs,poses,valid,pol,prefix)
        good=follower_evidence(prefix).accepted
        k,log=predict(obs,poses,valid,'renew17queue',prefix)
        if tag=='queue':return k,log
        select=np.flatnonzero((~good)&(k>=4))
        if not len(select):return k,log
        r=k[select];x,y,a=(t[select] for t in poses)
        # same initial brake, same steering side and no extra closure onto
        # the rear car assuming no longitudinal response within the maneuver
        col=np.arange(28)[None,:];ids=np.arange(len(select))
        candidate=(col>=4)&(col%4==r[:,None]%4)&((col//4)%2==(r[:,None]//4)%2)
        valid2=valid[select].copy()
        o=obs[select]
        sep=(o[:,-1,0,0]-o[:,-1,2,0])[:,None,None]+x-o[:,-1,2,2,None,None]*s.np.arange(1,76)*.04
        C=np.abs(np.cos(a));S=np.abs(np.sin(a))
        margins=np.maximum(abs(sep)-2.3*(1+C)-.925*S,abs(y+o[:,-1,0,1,None,None])-.925*(1+C)-2.3*S)
        safe=(margins>.30).all(-1)
        keep=valid2&candidate&safe
        keep[ids,r]=True
        if np.max(keep.sum(1))<=1:return k,log
        keys=[s.sha256(b''.join(p[i].tobytes() for p in [obs,prefix,valid,*poses])).digest() for i in select]
        F,e,h,w=(np.stack(o) for o in zip(*(mem[key] for key in keys)))
        F=F.clip(0,1)
        z=s.reselect(F,e,h,w,valid2,s.mild,s.cost,np.arange(28)>=4,priority=s.idx)
        assert np.array_equal(z.ego,r)
        keep &= z.eligible
        from experiments.solver.pairf_reselection import upper_quarter
        bg=e[:,:,:,3:];bh=h[:,:,:,3:]
        active=((np.where(keep[:,None,:,None],bg,-np.inf).max(2)-np.where(keep[:,None,:,None],bg,np.inf).min(2))>1e-9)[:,:,None,:]
        N=(w[:,:,None]*(np.minimum(bg,bh)*active).max(-1)).sum(1)
        P=upper_quarter((np.maximum(0,bg-bh)*active).max(-1),w)
        D=(bg*active).max(-1)
        value={'side':N+P,'drop':N,'direct':(D*w[:,:,None]).sum(1),'worst':upper_quarter(D,w)}[tag]
        j=s.idx[np.where(keep,F+s.cost+value,np.inf)[:,s.idx].argmin(1)]
        k[select]=np.where(active.any((1,2,3)),j,r)
        return k,log
    return control
s.closure=control_factory
if __name__=='__main__':
    tag,part,parts=sys.argv[1:4]
    for j,k in enumerate(s.SHIFT+s.NEW):
        if j%int(parts)==int(part):
            s.run(tag,k,31281647+761*j,1152,True,'hold ref queue side drop direct worst'.split())
