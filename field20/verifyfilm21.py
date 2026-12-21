from freeze21 import *
from media21 import cases,traces
for id,t,w,f in cases:
 _,kind,seed,case=id.split('_');seed=int(seed);i=int(case)
 mod=unseen17 if kind=='aware' else trial17
 data=mod.sample(kind,1536,seed).iloc[[i]]
 env=configure(mod,{})
 arr=dict(np.load(traces/(id+'.npz')))
 out={}
 for key,mode in [('buffer','bufferreserve'),('bufferplain','bufferreserveplain'),('solo','solo')]:
    tr,log=env(kind,data,'renew17'+mode,save=True)
    sz=len(arr[key])
    assert np.array_equal(log[:,2],arr[key+'log'][:,2]),(id,mode)
    assert np.array_equal(tr[0,:sz],arr[key])
    out[key]=tr[0,:sz];out[key+'gap']=mod.contacts(tr[0,:sz]);out[key+'log']=log
    print(id,mode,sz,log[0,2:],out[key+'gap'][-1,-1],flush=True)
 np.savez_compressed(traces/(id+'.npz'),**out)
