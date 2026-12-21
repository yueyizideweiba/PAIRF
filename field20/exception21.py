from unseen21 import *
k='cautious';seed=6834444
f=lambda m:pd.read_csv(DEST/f'hidden_{k}_{seed}_1536_{m}.csv')
mask=f('buffer').ego&~f('solo').ego
print(f('buffer')[mask].T)
mod=environment();a.unseen17=mod
d=mod.sample(k,1536,seed)[mask]
print(d.T)
env=configure(mod,{})
for m in ['solo','buffer','bufferplain','bufferkeep']:
 t,log=env(k,d,'renew17'+m,save=True);g=mod.contacts(t[0])
 print(m,log[:,1:].round(4),g.min(0), t[0,-1,:,:3])
