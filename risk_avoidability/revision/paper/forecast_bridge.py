"""Diagnostic only: score the same QTP trajectories with released GSSM-current.
Keep the official current-only GSSM baseline separate from this hybrid."""
from external_learned import *
from sklearn.metrics import average_precision_score as ap

@torch.no_grad()
def evaluate(net,es,os,ps,legacy):
    dt=.2
    time=np.arange(1,16)*dt
    xy,_,p=map(np.stack,zip(*ps))
    pos=np.array([o.position for o in os])
    vel=np.array([o.velocity for o in os])
    center=np.concatenate([xy,(pos[:,None]+vel[:,None]*time[:,None])[:,None]],axis=1)
    diff=np.diff(center,axis=2,prepend=np.broadcast_to(pos[:,None,None],(len(pos),9,1,2)))
    yaw=np.arctan2(diff[...,0],diff[...,1])
    yaw[:,:,0]=np.array([o.yaw for o in os])[:,None]
    for j in range(1,15):
        yaw[:,:,j]=np.where(np.linalg.norm(diff[:,:,j],axis=-1)>.1,yaw[:,:,j],yaw[:,:,j-1])
    v=np.array([e.velocity for e in es])
    speed=np.linalg.norm(v,axis=-1)
    direction=np.where(speed>1e-6,np.arctan2(*v.T),[e.yaw for e in es])
    start=np.array([e.position for e in es])
    df={}
    for k,coords,angle,rate in [('ego',start[:,None,None]+v[:,None,None]*time[:,None],direction[:,None,None],speed[:,None,None]),
                                ('sur',center,yaw,np.linalg.norm(diff,axis=-1)/dt)]:
        x,z=coords[...,0],coords[...,1]
        h,b=np.sin(angle),np.cos(angle)
        if legacy:x,z,h,b=z,x,b,h
        for key,val in dict(x=x,y=z,hx=h,hy=b,v=rate,vx=rate*h,vy=rate*b,acc=0.).items():
            df[key+'_'+k]=np.broadcast_to(val,yaw.shape).reshape(-1)
    dim=np.array([[s.dimensions[2] for s in es],[s.dimensions[2] for s in os],
              [(e.dimensions[0]+o.dimensions[0])/2 for e,o in zip(es,os)]])
    X,d=matrix(pd.DataFrame(df),np.repeat(dim,135,axis=1))
    q=[]
    for i in range(0,len(d),4096):
        mu,var=net(torch.tensor(X[i:i+4096],device=dev,dtype=torch.float32))
        q.append(torch_intensity(torch.tensor(d[i:i+4096],device=dev,dtype=torch.float32),mu.reshape(-1),log_var=var.reshape(-1)))
    return (torch.cat(q).cpu().numpy().reshape(yaw.shape)*p[...,None]).sum(1).max(-1)

def run():
    net=load('SafeBaseline')
    rows=[]
    for split,paths in [('original',[tmp/p.stem for p in files()]),('heldout',sorted(work.glob('*_*')))]:
        for path in paths:
            ds,r,items=pickle.loads(path.read_bytes())
            parts=[part for e,t,pp in items for part in pp]
            q=np.concatenate([evaluate(net,*list(zip(*parts[j:j+512]))[:3],ds=='highD') for j in range(0,len(parts),512)])
            idx=np.cumsum([0]+[len(pp) for e,t,pp in items])[:-1]
            rows.extend((split,ds,r,e,t['frame'],v) for (e,t,_),v in zip(items,np.maximum.reduceat(q,idx)))
    b=pd.DataFrame(rows,columns='split ds r e f bridge'.split())
    b.to_csv(out/'forecast_bridge.csv.gz',index=False)
    for key,name in [('original','benchmark.csv.gz'),('heldout','heldout.csv')]:
        d=pd.read_csv(out/name).merge(b.query('split==@key'),on=['ds','r','e','f'],validate='1:1')
        print(key,len(d),ap(d.label,d.bridge))
if __name__=='__main__':run()
