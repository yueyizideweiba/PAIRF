"""Build identical motion and map features for fitting, logged inference and simulation."""
import os
import numpy as np
import shapely as sh
DOM=('inD','rounD','highD','exiD')
def features(past,valid,neighbors,domain,area):
    # past/neighbor = x,y,yaw,width,length,vx,vy. Missing histories use a mask.
    pos=past[:,-1,:2];vel=past[:,-1,5:7];v=np.linalg.norm(vel,axis=-1)
    yaw=np.where(v>.25,np.arctan2(*vel.T),past[:,-1,2])
    c,s=np.cos(yaw),np.sin(yaw)
    R=np.stack([s,c,c,-s],1).reshape(-1,2,2)
    dv=(past[:,:,5:7]-vel[:,None])@R
    dx=(past[:,:,:2]-pos[:,None]+np.arange(19,-1,-1)[None,:,None]*.04*vel[:,None])@R
    a=-dv[:,[17,14,9,0]]/np.array([.08,.2,.4,.76])[None,:,None]
    mask=valid[:,[17,14,9,0]]
    a=np.clip(a*mask[...,None],-6,6)
    delta=past[:,:,2]-yaw[:,None]
    hist=np.concatenate([4*dx,dv,np.sin(delta[...,None])*6,valid[...,None]],-1)*valid[...,None]
    nb=np.concatenate([(neighbors[:,:,:2]-pos[:,None])@R/20,(neighbors[:,:,5:7]-vel[:,None])@R/10],-1)
    nb*=np.isfinite(neighbors[:,:,:1])
    nb=np.nan_to_num(nb).clip(-3,3)
    x=np.column_stack([hist.reshape(len(v),-1).clip(-5,5),a.reshape(len(v),-1),v/15,past[:,-1,3:5]/4,np.eye(4)[np.full(len(v),DOM.index(domain))],nb.reshape(len(v),-1)])
    # Drivable probes measured before decoding; 8 forward distances, 15 lateral offsets.
    dist=np.maximum(4,v)[:,None,None]*np.linspace(0,3.5,8)[None,:,None]
    u=np.stack(np.broadcast_arrays(dist,np.array([-16,-12,-9,-6,-4,-2,-1,0,1,2,4,6,9,12,16])[None,None]),-1)
    # Avoid cos(pi/2) roundoff flipping binary samples exactly on a road edge.
    # Use the archived convention when rebuilding the published weights and tables.
    axes=R if os.environ.get('PAIR_FROZEN_AXES')=='1' else np.where(abs(R)<np.finfo(float).eps,0.,R)
    probes=pos[:,None]+u.reshape(len(x),-1,2)@axes.transpose(0,2,1)
    sh.prepare(area)
    road=sh.intersects_xy(area,*np.moveaxis(probes,-1,0))
    assert np.isfinite(x).all()
    return x.astype('f'),road.astype('f'),R,pos,v
