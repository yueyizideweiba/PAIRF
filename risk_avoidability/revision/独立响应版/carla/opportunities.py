"""Measure actionable time before the two observed B--C contacts.
A collision timestamp is used strictly for post-hoc scoring, never for provision
of a command. Existing action masks are read, not regenerated after the event."""
from pathlib import Path
import json,gzip,csv
import numpy as np
from layout import axis
from planner import separation
def rollout(refs,p0,v0,brakes,delays,T=12.):
    n=len(brakes);m=len(v0)
    # All actors react to others' route-projected relative position. Feedback
    # gains and lag hypotheses are fixed, not taken from the simulated drivers.
    dt=.2;steps=int(T/dt)
    x=np.zeros((steps+1,3,n,m));v=x.copy()
    x[0]=p0;v[0]=v0
    samples=np.arange(1,16)*.2
    resp=np.arange(3)
    projections=np.empty((steps,3,n,m,3))
    ii,jj=np.where(~np.eye(m,dtype=bool))
    for k in range(steps):
        past=np.maximum(0,k-np.arange(1,4))
        old=x[past,resp];u=v[past,resp]
        pred=old[...,None]+u[...,None]*samples
        a=np.stack([axis(refs[j],pred[:,:,j,:]) for j in range(m)],axis=2)
        pose=np.stack([axis(refs[j],old[:,:,j]) for j in range(m)],axis=2)
        yaw=pose[...,2]
        dx=pose[:,:,None,:,0]-pose[:,:,:,None,0]
        dy=pose[:,:,None,:,1]-pose[:,:,:,None,1]
        along=dx*np.cos(yaw[...,None])+dy*np.sin(yaw[...,None])
        side=dy*np.cos(yaw[...,None])-dx*np.sin(yaw[...,None])
        heading=np.cos(yaw[:,:,None,:]-yaw[:,:,:,None])
        vfront=u[:,:,None,:];vsubj=u[:,:,:,None]
        leader=(along>=2.1)&(abs(side)<1.7)&(heading>.60)
        lead=.52*(along-6.8-1.1*vsubj)+.88*(vfront-vsubj)
        forecast=a[:,:,ii]-a[:,:,jj]
        sep=np.hypot(forecast[...,0],forecast[...,1])
        within=sep<4.8
        limit=np.where(within.any(-1),samples[np.argmax(within,axis=-1)],100.)
        # Approximate mutual yield with heterogeneous time gaps.
        obligation=(limit<3.)&(along[:,:,ii,jj]>1.5)&(abs(heading[:,:,ii,jj])<.90)
        # For opposing vehicles, consider projected turns and imminent conflicts.
        obligation|=(limit<1.6)&(heading[:,:,ii,jj]<-.9)&(sep.min(-1)<3.5)
        caution=-u[:,:,ii]/(1.5*np.maximum(.15,limit))
        bound=np.full_like(along,3.)
        bound[:,:,ii,jj]=np.where(obligation,caution,3.)
        desired=np.minimum(np.where(leader,lead,3.).min(-1),bound.min(-1))
        accel=np.clip(np.minimum(desired,.9*(7.7-u)),-5.1,1.6)
        accel[:,:,0]=-brakes*(dt*k>=delays)
        v[k+1]=np.maximum(0.,v[k]+dt*accel)
        x[k+1]=x[k]+.5*dt*(v[k+1]+v[k])
        projections[k]=np.stack([axis(refs[j],x[k+1,:,:,j]) for j in range(m)],axis=2)
    return projections
def diagnose(p):
    a=json.load(gzip.open(p))
    log=a['log']
    roads=np.load(a['spec']['town']+'.npz')
    refs=[roads[name] for name,s,u in a['spec']['poses']]
    rows=[]
    for t in log:
        info=t['info']
        if not info or t['step']/20.>11.25:continue
        n=len(info['eligible'])
        eligible=np.flatnonzero(info['eligible'])
        levels=np.r_[0.,np.tile(np.arange(1.,4.1,.5),(n-1)//7)][eligible]
        lag=np.r_[0.,np.repeat(np.arange(3)*.30,7)][:n][eligible]
        distinct=len(np.unique(np.round(levels*(lag==0.),4)))
        can_move=bool(t['v'][0]>.20 and distinct>1)
        row=dict(source=str(p),t=t['step']/20.,speed=round(t['v'][0],4),allowed=len(eligible),distinct_immediate=distinct,moving_choice=int(can_move))
        if can_move:
            tube=rollout(refs,t['pos'],t['v'],levels,lag)
            bc=separation(tube[:,:,:,4],tube[:,:,:,5])
            for tag,k in [('short',28),('long',60)]:
                gap=bc[:k].min(0)
                z=.5*(gap<=0.)+.5*np.clip(1-gap/1.25,0,1)
                row[tag+'_gap_diff']=round(np.ptp(gap,axis=1).max(),5)
                row[tag+'_score_diff']=round(np.ptp(z,axis=1).max(),5)
                row[tag+'_min']=round(gap.min(),5)
        rows.append(row)
    return rows
if __name__=='__main__':
    from check import save
    paths=[Path('raw/left1/101full.json.gz'),Path('raw/left1/111full.json.gz'),Path('extension/leftgap2/111full.json.gz')]
    rows=[row for p in paths for row in diagnose(p)]
    keys=list(dict.fromkeys(k for q in rows for k in q))
    save('opportunities.csv',[{k:r.get(k,'') for k in keys} for r in rows])
    for r in rows:
        if r['moving_choice']:print(r)
