from batch17 import *
import guard17
orig=guard17.rank
def diag(kind,seed,n):
 mod=unseen17 if kind in ('aware','occluded') else trial17
 data=mod.sample(kind,n,seed)
 path=next((out/'x17').glob(f'*_{kind}_{seed}_{n}_renew17solo.csv'))
 d=pd.read_csv(path)
 h=pd.read_csv(str(path).replace('renew17solo','hold'))
 q=d.bg&~h.hit
 data=data[q]
 if not len(data):return
 mem=[]
 def select(obs,poses,valid,pol,prefix):
    F,e,h,w=predict17(obs,poses,valid,'renew',prefix)
    k,log=decide17(F,e,h,w,valid,'renew17solo')
    i=np.arange(len(k)); f=F[i,k,None];r=e[i,:,k,:][:,:,None,:]
    hard=((e[:,:,:,:3]>=1.)&(r[:,:,:,:3]<1.)).any((1,3))
    scope=valid&(~(valid&comfort&(F<=.05)).any(1)[:,None]|comfort)
    ok=scope&~hard&(F<=f)
    bg=(w[:,:,None]*e[:,:,:,3:].max(-1)).sum(1)
    pos=(w[:,:,None]*(e[:,:,:,3:]-h[:,:,:,3:]).clip(min=0).max(-1)).sum(1)
    cost=.008*((B/6)**2+np.repeat([0.,.25,.25,1.,1.],4))
    less=lambda a,v:a[i,k]-np.where(v,a,np.inf).min(1)
    def buy(v):return np.where(v&(pos<pos[i,k,None]-1e-5),F-f,np.inf).min(1)
    mem.append(pd.DataFrame(dict(kind=kind,frame=prefix.shape[1]-1,k=k,F=f[:,0],pos=pos[i,k],bg=bg[i,k],ok=ok.sum(1),save=less(bg,ok),reduce=less(pos,ok),off=less(pos,scope&~hard),extra=buy(valid&~hard),best=less(pos,valid))))
    return k,log
 mod.control17=select
 res=mod.simulate(kind,data,'renew17solo')
 assert res.bg.all()
 a=pd.concat(mem);a.to_csv(out/'x21'/f'diag_{kind}.csv',index=False)
 print(kind,len(data),a.groupby('frame').apply(lambda s:pd.Series(dict(n=len(s),move=(s.k!=0).sum(),hi=(s.F>.05).sum(),P=(s.pos>0).sum(),N=(s.bg>0).sum(),alt=(s.ok>1).sum(),bg=(s.save>0).sum(),save=(s.reduce>0).sum(),low=((s.reduce>0)&(s.F<=.05)).sum(),risk=(s.off>0).sum(),plus=(s.extra<=.05).sum(),raw=(s.best>0).sum())),include_groups=False),flush=True)
if __name__=='__main__':
 for k in [('restart',7511437,3072),('resume',7511453,1536),('cross',7511467,1536),('aware',7511473,1536),('occluded',4027193,1536)]:diag(*k)
