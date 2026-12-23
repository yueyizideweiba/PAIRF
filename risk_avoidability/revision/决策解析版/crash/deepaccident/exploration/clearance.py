"""Re-evaluate immediate braking and steering for a persistently predicted threat."""
from pathlib import Path
import pandas as pd,numpy as np
from method import vehicle_paths, ACTIONS,TIMES,histories,MOTOR
import method
from detection import gap
method.DELAYS=np.zeros(1)
B,L=ACTIONS.T
def horizon(hist,eid,seconds=2.):
    table,h,valid=histories(hist,eid)
    ego=table.iloc[0]
    v=np.linalg.norm(h[0,-1,5:])
    s=np.array([ego.x,ego.y,ego.yaw,ego.L,ego.W,v])
    gtime=TIMES[TIMES<=seconds];n=len(gtime)
    x,y,yaw=vehicle_paths(s)[0,:,:n,:].transpose(2,0,1)[:,None]
    nb=table.iloc[1:];motor=nb.cls.isin(MOTOR).values
    pp=h[1:,-1,:2];u0=nb.yaw.values
    vel=(pp-h[1:,-11,:2])/.4
    vel[~valid[1:,-11]]=h[1:,-1,5:][~valid[1:,-11]]
    dtheta=-(h[1:,-1,2]-h[1:,-11,2])/.4
    dtheta[~valid[1:,-11]|~motor]=0.
    dtheta=np.clip(dtheta,-.6,.6)
    result=[]
    for rot,sc in [(0.,1.),(1.,1.),(0.,.9),(0.,1.1)]:
        angle=u0[:,None]+dtheta[:,None]*rot*gtime
        mid=dtheta[:,None]*rot*(gtime-.02)
        vx,vy=vel.T[:,:,None]
        X,Y=(pp[:,:,None]+sc*.04*np.cumsum(np.stack([vx*np.cos(mid)-vy*np.sin(mid),vy*np.cos(mid)+vx*np.sin(mid)],axis=1),axis=-1)).transpose(1,0,2)
        g=gap(x,y,yaw,ego.L,ego.W,X[:,None,:],Y[:,None,:],angle[:,None,:],nb.L.values[:,None,None],nb.W.values[:,None,None])
        result.append(g)
    # Four matched branches, all targets x actions x time steps. Include zero action for comparison.
    return np.stack(result)
def select(g,valid,F,H,v,under_brake=False,turn=True,useH=True,shield=True):
    # Use bounded projected overlap even when contact indicators saturate.
    worst=g.min(-1);z=np.clip(worst,-1.5,1.5)
    nominal=worst[0].min(0)
    nominal_safe=nominal>=.30
    aggregate=z.min(1).mean(0)
    no_new=(worst[0]>=np.minimum(worst[0,:,:1],.30)-1e-6).all(0)
    # A warning can overlap an ongoing avoidance response. Do not substitute weaker braking.
    ok=valid.copy()
    if under_brake: ok&=(B>=4)&(L==0)
    if not turn:ok&=(L==0)
    if shield:ok&=(L==0)|no_new
    if not ok.any():return 0
    if (nominal_safe&ok).any():
        ok&=nominal_safe
        if (ok&(L==0)).any():ok&=L==0
    else:
        margin=np.where(ok,nominal,-np.inf)
        ok&=margin>=margin.max()-.3
        if (ok&(L==0)).any():ok&=L==0
    if not ok.any():return 0
    # Treat branch-to-branch gap differences below the same 30 cm as a tie.
    ok&=aggregate>=aggregate[ok].max()-.3
    cost=.008*((B/6.)**2+np.select([L==0,np.abs(L)<2],[0.,.25],1.))
    ref=np.argmin(np.where(ok,F+cost,np.inf))
    ix=np.argmin(np.where(ok&(F<=F[ref]+1e-7),F+cost+H,np.inf)) if useH else ref
    return int(ix)
def compare():
    files=['replay.csv','proposals.csv']
    x=pd.read_csv(files[0]);a=pd.read_csv(files[1])
    variants=['headbrake','raw','horizon','noH','noShield']
    outputs=[]
    for r in x[x.strategy=='protected'].itertuples():
        info=r._asdict();del info['Index']
        q=x[(x.uid==r.uid)&(x.eid==r.eid)&(x.wait==r.wait)&(x.split==r.split)]
        record=q[q.strategy=='record'].iloc[0]
        eligible=r.reason=='available'
        if eligible:
            d=pd.read_csv(('confirm/' if r.split=='test' else '')+'tracks/'+r.uid+'.csv.gz')
            hist=d[d.f<=r.execute]
            e=hist[hist.id==r.eid].sort_values('f')
            u=np.linalg.norm(np.diff(e[['x','y']].values[-5:],axis=0),axis=1)*10
            slowing=(u[-2:].mean()-u[:2].mean())/.2 < -1.
            g=horizon(hist,r.eid)
            choices=a[(a.uid==r.uid)&(a.eid==r.eid)&(a.wait==r.wait)&(a.split==r.split)].set_index('index').reindex(range(len(ACTIONS)))
            valid=choices.F.notna().to_numpy()
            F=choices.F.to_numpy(); H=choices.H.to_numpy()
        for strategy in variants:
            row=dict(info,strategy=strategy)
            if eligible:
                ix=select(g,valid,F,H,u[-1],slowing and strategy!='raw',turn=strategy!='headbrake',useH=strategy!='noH',shield=strategy!='noShield')
                chosen=choices.loc[ix] if ix>0 else record
                row.update(index=ix,active=int(ix>0),b=B[ix],lat=L[ix],ongoing_brake=int(slowing))
                for c in ['hit','at','object','min_gap']:row[c]=chosen[c]
            outputs.append(row)
    out=pd.concat([x,pd.DataFrame(outputs)])
    out.to_csv('contrast.csv',index=False)
    print(out[out.wait==7].groupby(['split','strategy']).agg({'active':'sum','hit':'sum'}))
if __name__=='__main__':compare()
