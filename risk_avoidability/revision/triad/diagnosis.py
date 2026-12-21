"""Estimate how many replay failures have an unchosen contact-free candidate.
No oracle labels or future observations enter the decision module.
"""
from analysis_triad import collect, keys, out, np, pd, L, B
from decision import select
def diagnose(site):
    z,q,_=collect(site)
    take=q['road'][:,0]
    road,hit,W,H,G=[q[k][take] for k in ('road','hit','w','h','g')]
    stage,ref,chosen=select(W,H,road)
    frame=z.loc[take,keys].copy()
    frame['site']=site;frame['phase']=stage
    i=np.arange(len(frame))
    for col,mask in [('brake',L==0),('single',(L==0)|(B==0)),('full',True),('bounded',H<=.02)]:
        frame['miss_'+col]=~(road & ~hit & mask).any(1)
    frame['ref_hit']=hit[i,ref]
    frame['tier_hit']=hit[i,chosen]
    frame['has_alt']=frame.ref_hit & ~frame.miss_full
    frame['net_below_new_above']=(G[i,ref]<=.02)&(H[i,ref]>.02)
    frame['ref_exceeds']=H[i,ref]>.02
    frame['any_gap']=(road & (G<=.02) & (H>.02)).any(1)
    frame['min_safe_score']=np.where(road & ~hit,W,np.inf).min(1)
    frame['missed_budget']=frame.has_alt & (frame.min_safe_score<=.05)
    frame['tier_has_alt']=frame.tier_hit & ~frame.miss_full
    return frame
if __name__=='__main__':
    d=pd.concat([diagnose(test) for test in (False,True)],ignore_index=True)
    assert not ((d.miss_full & ~d.ref_hit)|(d.miss_full & ~d.miss_single)|(d.miss_single & ~d.miss_brake)).any()
    d.to_csv(out/'diagnosis.csv.gz',index=False)
    print(d.groupby(['site','phase'])[list(d.columns[6:])].sum().to_string())
    print(d.groupby('site')[list(d.columns[6:])].sum().to_string())
