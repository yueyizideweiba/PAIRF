from pulse21 import *
from read21 import fetch
def examples(tag):
    d=fetch(tag)
    for (k,seed),df in d.groupby(['kind','seed']):
        a1={p:x.set_index('case') for p,x in df.groupby('method')}
        if not all(p in a1 for p in ['buffer','bufferplain','solo']):continue
        keep=a1['solo'].new & a1['bufferplain'].new & a1['buffer'].success
        ids=np.where(keep)[0]
        if not len(ids):continue
        mod=unseen17 if k in ('aware','occluded') else trial17
        if tag=='hidden':
            from unseen21 import environment
            mod=environment();a.unseen17=mod
        total=len(keep)
        dat=mod.sample(k,total,int(seed)).iloc[ids]
        env=configure(mod,{})
        tracks={};logs={}
        for m in ['buffer','bufferplain','solo']:
            tracks[m],logs[m]=env(k,dat,'renew17'+m,save=True)
        for j,i in enumerate(ids):
            snaps={};l=[]
            for m in tracks:
                t=tracks[m][j]
                g=mod.contacts(t)
                times=np.where(g.min(1)<=0)[0]
                stop=times[0] if len(times) else 125
                assert stop==a1[m].loc[i,'stop']
                snaps[m]=t[:stop+1]
                snaps[m+'gap']=g[:stop+1]
                snaps[m+'log']=logs[m][logs[m][:,0]==j]
                l.extend([stop,round(g[:stop+1,5].min(),2),[int(q) for q in snaps[m+'log'][:,2] if q>=4]])
            print(tag,k,seed,i,l,'R x diff',round(snaps['buffer'][len(snaps['bufferplain'])-1,2,0]-snaps['bufferplain'][-1,2,0],2),flush=True)
            np.savez_compressed('/dev/shm/%s_%s_%d_%d.npz'%(tag,k,seed,i),**snaps)
if __name__=='__main__':
    for tag in sys.argv[1:]:examples(tag)
