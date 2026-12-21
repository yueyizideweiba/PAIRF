from traffic6 import *
from analysis5 import get
def common(label,k,seed):
 base=sample(k,1024,seed)
 rows=[];gaps=[];tlist=[]
 for p in ['node','guard']:
    ref=get(label,k,p)
    tracks=[]
    for j in range(0,len(base),96):
        t,log=simulate(k,base.iloc[j:j+96],p,18,True)
        g=contacts(t.reshape(-1,4,5)).reshape(len(t),126,6)
        stop=np.where((g<=0).any(-1),np.arange(126),125).min(1)
        np.testing.assert_array_equal(stop,ref.stop.to_numpy()[j:j+len(t)])
        np.testing.assert_array_equal((g<=0).any((1,2)),ref.hit.to_numpy()[j:j+len(t)])
        tracks.append(g)
    gaps.append(np.concatenate(tracks));tlist.append(ref.stop.to_numpy())
 common=np.minimum(*tlist)
 for g in gaps:
    d=np.where(np.arange(126)[None,:,None]<=common[:,None,None],g,np.inf).min(1)
    rows.append(d)
 d=pd.DataFrame(dict(kind=k,case=base.case,stop=common,direct=rows[0][:,3:].min(1),guard=rows[1][:,3:].min(1),rc0=rows[0][:,5],rc1=rows[1][:,5]))
 d.to_csv(out/f'prefix5_{k}.csv',index=False)
 print(k,*[(x,(d.direct<=x).sum(),(d.guard<=x).sum()) for x in [0,.3,1.,1.5]],flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:
    label,k,seed=s.split('-');common(label,k,int(seed))
