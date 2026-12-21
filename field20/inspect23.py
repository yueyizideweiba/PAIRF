from lock22 import *
m=simulator()
a.trial17=a.unseen17=m
for j,k in enumerate(families):
 seed=5190161+71*j
 def get(pol):return pd.read_csv(DEST/f'final_{k}_{seed}_768_{pol}.csv')
 b=get('bufferreservelock');s=get('solo');h=get('hold')
 mask=(b.ego&~s.ego)|(b.bg&~h.hit&~s.hit)
 ids=np.where(mask)[0]
 if not len(ids): continue
 dat=m.sample(k,768,seed).iloc[ids]
 env=configure(m,{})
 tr,l=env(k,dat,'renew17bufferreservelock',save=True)
 for i,row in enumerate(ids):
    l0=l[(l[:,0]==i)&(l[:,2]!=l[:,3])][0]
    print(k,row,'E' if b.ego.iloc[row] else 'B',b.stop.iloc[row],'lag',round(dat.lag.iloc[i],2),l0[1:].round(3),flush=True)
