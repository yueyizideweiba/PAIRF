from trial15c import *
from results15 import D,C
# Choose from the first recorded loss reversals with a verified safe five-second baseline.
seed=2942051
items=pd.read_csv(D/'switches.csv').query('seed==@seed and holdhit==0 and offbg==1 and fullhit==0')
d=sample('restart',768,seed).iloc[items.case]
for tag,policy in [('hold','hold'),('off',C+'zero'),('full',C)]:
    q,log=simulate('restart',d,policy,save=True)
    for j,row in enumerate(items.itertuples()):
        g=contacts(q[j]);stop=int(row.offstop if tag=='off' else 125)
        assert (g[:stop]>0).all()
        assert (g[stop]<=0).any()==(tag=='off')
        if tag=='off':assert g[stop,5]<=0
        actions=log[log[:,0]==j,1:]
        np.savez(D/f'trace_{row.case}_{tag}.npz',g=g[:stop+1],xy=q[j,:stop+1],actions=actions)
        print(row.case,tag,row.offstop,'p',q[j,row.offstop,:,:2].round(1).tolist(),'a',actions[:,1].astype(int).tolist(),'g',g[:stop+1,5].min().round(2))

