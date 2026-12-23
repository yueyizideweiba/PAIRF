from watch import CARLA,Observer,HERE
import numpy as np, json,gzip,sys
from pathlib import Path
def source(name,mode='full'):
    return json.load(gzip.open(CARLA/'camera'/name/(mode+'.json.gz')))
def logs(name):
    z=source(name)
    s=z['spec']
    with np.load(CARLA/'Town05.npz') as roads:
        obj=Observer([roads[k] for k,_,_ in s['poses']],'full',s['targets'],s['cruise'][0])
    history=[]
    for i,r in enumerate(z['log']):
        xy=np.array(r['xyz'])[:,[0,1,3]];xy[:,2]=np.deg2rad(xy[:,2])
        history.append((np.asarray(r['pos']),np.asarray(r['v']),xy,None))
        if i%5:continue
        inf=r['info']
        seq=history
        if i<10:
            # Only active steps store the pre-roll speed difference. Earlier
            # inactive frames have no field unless a live capture is available.
            if not inf:
                obj.epoch+=1
                yield None
                continue
            seq=[(None,history[-1][1]-.5*np.array(inf['observed_a']))]*(11-len(history))+history
        q=obj.decide(seq)
        assert q.keys()==inf.keys(),(i,name,inf.keys(),q.keys())
        for k in q:np.testing.assert_allclose(q[k],inf[k],rtol=1e-9,atol=1e-9,err_msg='%s %s %s'%(i,name,k))
        d=obj.panel
        if q:
            assert np.allclose(d['risk'].max(1).mean(0),q['per_object'])
            assert np.allclose(d['risk'][:,:,:,q['primary']-1].max(1).mean(0),q['score'])
        yield d
def frames(name):
    for i,d in enumerate(logs(name)):
        path=HERE/'records'/name/('state%03d.npz'%i)
        if path.exists():
            with np.load(path) as f:z=dict(f)
            if d is not None:
                for k in d:np.testing.assert_allclose(d[k],z[k],atol=1e-7,rtol=1e-7)
            d=z
        yield d
if __name__=='__main__':
 for n in ['middle','merge','crossing','left']:
    ds=list(frames(n))
    print(n,len(ds),sum(v is not None for v in ds),[(int(d['step']),round(float(d['actions'][int(d['k']),0]),1),float(d['actions'][int(d['k']),1])) for d in ds if d is not None and d['primary']][:12])
