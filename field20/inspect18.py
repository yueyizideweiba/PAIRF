import numpy as np,json
from pathlib import Path
d=Path(__file__).parent/'study/x17/tr18'
for f in d.glob('*_remove.npz'):
 tag=f.stem[:-7]
 a=np.load(d/(tag+'_aligned.npz'));b=np.load(f)
 v=a['trace'];r=b['trace'];n=min(len(v),len(r));k=int(a['ego'])
 z=np.linalg.norm(v[:n,k,:2]-r[:n,k,:2],axis=1)
 ts=[i for i,c in enumerate(json.loads(str(a['commands']))) if c and c['aligned'][2]!=c['remove'][2]]
 if not ts:continue
 print(tag,'steps',ts,n,'peak',z.argmax(),z.max(),'velocity',np.abs(np.linalg.norm(v[:n,k,2:4],axis=1)-np.linalg.norm(r[:n,k,2:4],axis=1)).max(),flush=True)
 for t in set([ts[0],z.argmax()]):
    x=v[t,k];print(t,x[:9].round(1),[(int(v[t,idx,8]),(v[t,idx,:2]-x[:2]).round(1).tolist()) for idx in np.argsort(np.linalg.norm(v[t,:,:2]-x[:2],axis=1))[1:4]])

