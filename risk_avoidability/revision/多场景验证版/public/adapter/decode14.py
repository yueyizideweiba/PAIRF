"""Frozen MapQTP for an unseen domain. Only the current and past observations, and static map, enter this path."""
import numpy as np, shapely as sh, torch, functools
from pathlib import Path
from road_fit import MapQTP,features
@functools.lru_cache(1)
def net():
    torch.set_num_threads(1)
    m=MapQTP()
    m.load_state_dict(torch.load(Path(__file__).parent/'study/map37.pt',map_location='cpu',weights_only=True))
    return m.eval()

def surface(raw,off):
    lines=[]
    for road in raw['roads']:
        if road['type']=='lane' and len(road['geometry'])>1 and road.get('map_element_id')!=3:
            lines.append(np.array([(v['x'],v['y']) for v in road['geometry']])-off)
    return sh.buffer(sh.multilinestrings([sh.linestrings(l) for l in lines]),1.85,quad_segs=2) if lines else sh.GeometryCollection()
@torch.inference_mode()
def forecast(h,k,road):
    st=h[-1]
    alive=(st[:,10]==0)&(st[:,9]==1)&(st[:,0]>-9000)&(st[:,5]>0)&(abs(st[:,7]-st[k,7])<3)
    dist=np.linalg.norm(st[:,:2]-st[k,:2],axis=1)
    ids=np.flatnonzero(alive&(dist<60)&(np.arange(len(st))!=k))
    if not len(ids):return None
    ids=ids[np.argsort(dist[ids])[:6]]
    t=np.arange(-19,1)*.4+len(h)-1
    y=np.stack(h)[:,ids][:,:,[0,1,4,6,5,2,3]]
    y[:,:,2]=np.unwrap(np.pi/2-y[:,:,2],axis=0)
    l=np.maximum(0,np.floor(t).astype(int))
    u=np.maximum(0,np.ceil(t).astype(int))
    v=y[l]+(y[u]-y[l])*(t-l)[:,None,None]
    ok=(t[:,None]>=0)&(y[l,:,0]>-9000)&(y[u,:,0]>-9000)
    nei=np.full((len(ids),4,7),np.nan)
    for j,i in enumerate(ids):
        d=np.linalg.norm(st[:,0:2]-st[i,0:2],axis=1)
        d[~alive]=np.inf;d[i]=np.inf
        a=np.argsort(d)[:4];a=a[d[a]<60.]
        nei[j,:len(a)]=st[a][:,[0,1,4,6,5,2,3]]
    x,m,R,pos,vel=features(v.transpose(1,0,2),ok.T,nei,'inD',road)
    x[:,131:135]=0.
    med,width,logits,mis=net()(*[torch.as_tensor(a,dtype=torch.float32) for a in (x,m,vel)])
    p=torch.sigmoid(mis[:,None]);pi=torch.cat(((1-p)*logits.softmax(1),p),1).numpy()
    pred=med.numpy()@R[:,None].swapaxes(-1,-2)+pos[:,None,None]
    cv=pos[:,None]+st[ids,None,2:4]*(np.arange(1,16)*.2)[:,None]
    pred=np.concatenate([pred,cv[:,None]],1)
    vel=np.diff(pred,axis=2,prepend=np.broadcast_to(pos[:,None,None],pred[:,:,:1].shape))
    angle=np.where((vel**2).sum(-1)<.0001,st[ids,None,None,4],np.arctan2(vel[...,1],vel[...,0]))
    assert np.allclose(pi.sum(1),1) and np.isfinite(pred).all()
    return pred,angle,pi,st[ids,5:7],st[k,5:7]

def score(fore,poses):
    if fore is None or not poses:return 0.
    pred,ang,pi,dims,e=fore
    T=min(len(poses),15)
    a=np.stack(poses[:T],axis=1)[:,None,None]
    dx,dy=np.moveaxis(pred[None,:,:,:T]-a[...,:2],-1,0)
    ha=a[...,2];hb=ang[None,:,:,:T]
    l,w=dims.T[:,:,None,None]
    c=np.abs(np.cos(ha-hb));s=np.abs(np.sin(ha-hb))
    def sep(h,L,W):
        return np.maximum(np.abs(dx*np.cos(h)+dy*np.sin(h))-L*.5,np.abs(dx*np.sin(h)-dy*np.cos(h))-W*.5)
    g=np.maximum(sep(ha,e[0]+l*c+w*s,e[1]+l*s+w*c),sep(hb,l+e[0]*c+e[1]*s,w+e[0]*s+e[1]*c))
    g=np.where(a[...,3]>0,np.inf,g).min(-1)
    return .5*sum(1-(1-(pi*x).sum(-1)).prod(-1) for x in (g<=0,np.clip(1-g/1.5,0,1)))

