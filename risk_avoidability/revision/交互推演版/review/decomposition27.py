"""Account for changes in the ranking, using the original 11,520 episode test panel.
Run under field20/env21.sh with field25 in PYTHONPATH. The reference trace is the
deployed original PAIRF, not the ego-only or direct policies. Never use future labels
in choosing an action. Each policy's closed-loop outcomes come from the archived CSVs.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import study25 as s
from experiments.solver.pairf_reselection import reselect, upper_quarter

def derive(F, pairs, h, w, valid):
    F=F.clip(0,1)
    selection=reselect(F,pairs,h,w,valid,s.mild,s.cost,np.arange(28)>=4,priority=s.idx)
    ok=selection.eligible
    S=pairs[:,:,:,3:]; H=h[:,:,:,3:]
    vary=np.where(ok[:,None,:,None],S,-np.inf).max(2)-np.where(ok[:,None,:,None],S,np.inf).min(2)>1e-9
    active=vary[:,:,None,:]
    D=(active*S).max(-1)
    n=(active*np.minimum(S,H)).max(-1)
    x=(active*np.maximum(S-H,0.)).max(-1)
    def avg(t):return (t*w[:,:,None]).sum(1)
    bias=n+x-D
    assert np.min(bias)>-1e-12
    b=avg(bias)
    z=upper_quarter(x,w)-avg(x)
    assert np.min(z)>-1e-12
    assert np.allclose(selection.common+selection.increment,avg(D)+b+z,atol=1e-12,rtol=0)
    anyv=vary.any((1,2))
    positive=(avg(x)>1e-9)&ok
    def pick(add):
        merit=np.where(ok,F+s.cost+add,np.inf)
        return np.where(anyv,s.idx[merit[:,s.idx].argmin(1)],selection.ego)
    direct=pick(avg(D))
    rawtail=pick(upper_quarter(D,w))
    mean=pick(avg(n)+avg(x))
    noP=pick(avg(n))
    paired=selection.chosen
    def spread(x):return np.where(ok,x,-np.inf).max(1)-np.where(ok,x,np.inf).min(1)
    def at(t,a):return t[np.arange(len(F)),a]
    return paired,dict(eligible=ok.sum(1),sensitive=anyv,multi=(vary.sum(2)>1).any(1),
                        positive=positive.any(1),new_diff=spread(avg(x))>1e-9,overlap_bias=((b>1e-9)&ok).any(1),
                        premium_diff=spread(z)>1e-9,direct_diff=(paired!=direct),mean_diff=mean!=direct,
                        rawtail_diff=paired!=rawtail,drop_diff=paired!=noP,ego=selection.ego,paired=paired,direct=direct,noP=noP,
                        rawtail=rawtail,mean=mean,delta_inc=at(avg(x),paired)-at(avg(x),direct),
                        delta_total=at(avg(D),paired)-at(avg(D),direct),max_bias=at(b,np.where(ok,b,-np.inf).argmax(1)),
                        max_prem=at(z,np.where(ok,z,-np.inf).argmax(1)),max_new=at(avg(x),np.where(ok,avg(x),-np.inf).argmax(1)))
def run(kind,seed,n,dest):
    mod,k,env=s.environment(kind,False)
    base=mod.sample(k,n,seed)
    rows=[]
    def control(obs,poses,valid,pol,prefix):
        F,e,h,w=s.a.world(obs,poses,valid,prefix)
        a,t=derive(F,e,h,w,valid)
        r=t['ego'];i=np.arange(len(a));records.append(pd.DataFrame(t))
        return a,np.column_stack((r,r,F[i,r],F[i,a],np.zeros((len(i),4))))
    env['control17']=control
    prior=pd.read_csv(s.output/f'factor_{kind}.csv.gz')
    prior=prior[prior['mode']=='all'].set_index('case').sort_index()
    assert len(prior)==n and prior.seed.eq(seed).all()
    for j in range(0,n,192):
        data=base.iloc[j:j+192]
        records=[]
        trace,L=env['simulate'](k,data,'renew17all',save=True)
        q=pd.concat(records,ignore_index=True)
        q.insert(0,'tick',L[:,1].astype(int))
        q.insert(0,'case',data.case.to_numpy()[L[:,0].astype(int)])
        assert np.array_equal(L[:,2],q.paired)
        old=prior.loc[data.case]
        contact=(s.trial17.contacts(trace[:,1:].reshape(-1,4,5))<=0.).reshape(len(data),125,6)
        tick=np.where(contact.any((1,2)),contact.any(2).argmax(1)+1,125)
        who=contact[np.arange(len(data)),tick-1]
        assert np.array_equal(old.stop,tick)
        assert np.array_equal(who,old[['front','rear','other','FR','FC','RC']])
        assert np.array_equal((q.paired!=q.ego).groupby(q.case).sum(),old.changed)
        rows.append(q)
    out=pd.concat(rows,ignore_index=True)
    out.insert(0,'kind',kind)
    out.insert(1,'seed',seed)
    out.to_csv(dest/f'{kind}.csv.gz',index=False)
    print(kind,len(out),out.iloc[:,5:15].sum().to_dict(),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,default=0);parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    dest=Path(__file__).parent/'decisions';dest.mkdir(exist_ok=True)
    for _,kind,seed,n in s.verify[args.worker::args.workers]:
        run(kind,seed,n,dest)
