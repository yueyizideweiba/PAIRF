from updated import *
import time
def waitfile(f):
    for i in range(900):
        if f.exists():
            time.sleep(.15)
            return f
        time.sleep(1)
    raise FileNotFoundError(f)
def evalbatch(sub,n):
    es=[p[0][0] for e,r0,p in sub]
    pose=poses(es)
    parts=[v for e,r0,p in sub for v in p]
    idx=np.repeat(np.arange(len(sub)),[len(p) for e,r0,p in sub])
    q,sat=transformed(parts,pose,idx)
    pairs=[]
    for delta in [0.,.3]:
        if delta:
            q[...,7:11]+=delta;q[...,12:15]+=delta
        pairs.append([v[...,0].clip(0,1).reshape(-1,2,20) for v in quadrature(q,[[0.,0.]],n,transitions=True)])
    data=[]
    for i,(e,t,p) in enumerate(sub):
        mar=sat[idx==i].reshape(-1,2,20)
        hit=mar<=0
        d=dict(e=e,f=t['frame'],action=np.arange(20),hit=hit.any((0,1)),new=(hit&~hit[:,:,:1]).any((0,1)),margin=mar.min((0,1)))
        for suffix,(r,h) in zip(['','p'],pairs):
            z=r[idx==i]
            d['w'+suffix]=(1-(1-z).prod(0)).max(0)
            d['h'+suffix]=h[idx==i].max((0,1))
            d['g'+suffix]=(z-z[:,:,:1]).max((0,1))
        data.append(pd.DataFrame(d))
    return pd.concat(data,ignore_index=True)
def evalfile(f,n=256):
    dst=new/(f.name+'.actions.gz')
    if dst.exists():return
    ds,r,sets,log=pickle.loads(waitfile(new/(f.name+'.pkl')).read_bytes())
    rows=sets[1]
    a=pd.concat([evalbatch(rows[i:i+24],n) for i in range(0,len(rows),24)],ignore_index=True)
    assert (a.wp>=a.w-1e-6).all()
    a.to_csv(dst,index=False)
    print(f.name,len(rows),flush=True)
if __name__=='__main__':
    for f in paths():
        if 'tum' in sys.argv:
            waitfile(new/(f.name+'.pkl'))
            if f==paths()[0]:stabilize()
            checktum(f)
        else:evalfile(f)
