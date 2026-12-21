"""Post-protocol diagnostics. Keep all seed-37 cases, rules, and weights except the predictor."""
import numpy as np
import pandas as pd
from metrics3 import loop, paired, out
from scipy.stats import binomtest
def simulate():
    import conditional as c
    import loop as l
    import updated as u
    c.activate()
    try:
        l.root=out/'blind_control'
        l.root.mkdir(exist_ok=True)
        l.infer=lambda a: u.infer(a,mode='blind')
        for seed in (90451,90217):
            l.run(seed,512,18,['pair'])
    finally:
        l.infer=u.infer
def diagnostic():
    rng=np.random.default_rng(9935)
    rows=[]
    for pol in ['brake','pair','legacy','hard','nopair','blind']:
        groups=[]
        for seed in (90451,90217):
            s=loop(seed)
            z=s['full']
            x=(pd.concat([pd.read_csv(out/'blind_control'/f'{seed}_512_18_{k}_pair.csv') for k in ('merge','cross')],ignore_index=True)
               if pol=='blind' else s[pol])
            assert z[['case','kind']].equals(x[['case','kind']])
            groups.extend((q.hit.astype(int)-z.loc[q.index,'hit'].astype(int)).to_numpy() for _,q in x.groupby('kind'))
        diff=np.vstack(groups)
        assert diff.shape==(4,512)
        good,bad=(diff>0).sum(),(diff<0).sum()
        # Stratified resampling of the paired binary outcomes including ties.
        draws=np.array([rng.multinomial(512,np.bincount(g+1,minlength=3)/512,20000) for g in diff])
        interval=np.quantile((draws[:,:,2]-draws[:,:,0]).sum(0)/2048*100,[.025,.975])
        rows.append((pol,int(354+diff.sum()),good,bad,diff.mean()*100,*interval,binomtest(good,good+bad).pvalue if good+bad else 1))
    t=pd.DataFrame(rows,columns='reference hit gain loss diff_pp lo hi p'.split())
    t.to_csv(out/'attribution3.csv',index=False)
    print(t.to_string(index=False))
if __name__=='__main__':
    simulate()
    diagnostic()
