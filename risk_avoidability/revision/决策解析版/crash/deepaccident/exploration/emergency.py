"""Short-horizon clearance during a confirmed crossing threat."""
import numpy as np
from clearance import horizon
from method import histories,ACTIONS
def select(hist,eid,target,valid,F,H,rear_ok):
    b,l=ACTIONS.T
    tab,_,_=histories(hist,eid)
    near=tab.iloc[1:]
    i=np.flatnonzero(near.id.to_numpy()==target)
    if not len(i):return {k:0 for k in ['margin','noH38','strong','simple','unguarded','brake38']}
    i=i[0]
    g=horizon(hist,eid,3.)
    # Evaluate the warning's near-term risk before testing all alternative contacts.
    ttc=np.argmax(g[0,i,0]<=0)+1
    limit=min(75,ttc+int(.5/.04))
    # Fallback to 2 s if the more recent .3 s estimate and the .4 s branch disagree.
    if not (g[0,i,0]<=0).any():limit=50
    q=np.min(g[...,:limit],axis=-1)
    nominal=q[0].min(0)
    new=(q[0]>=np.minimum(.30,q[0,:,:1])-1e-6).all(0)
    alert=q[:,i]
    no_worse=alert[0]>=np.minimum(.3,alert[0,0])-1e-6
    shift=np.clip(alert,-1.5,1.5).mean(0)
    slack=np.clip(q.min(1),-1.5,1.5).mean(0)
    cost=.008*((b/6.)**2+np.select([l==0,np.abs(l)<2],[0.,.25],1.))
    a={}
    for name in ['margin','noH38','strong','simple','unguarded','brake38']:
        ok=valid.copy()
        if name!='unguarded':ok&=new
        if name=='brake38':ok&=(l==0)
        if name=='strong':
            ok&=no_worse&(l==0)
            a[name]=int(np.where(ok,b,-1).argmax()); continue
        if name!='unguarded':ok&=rear_ok
        if not ok.any():a[name]=0;continue
        if name=='simple':
            a[name]=int(np.where(ok,b,-1).argmax());continue
        if np.max(nominal[ok])>=.3:ok&=nominal>=.3
        elif np.max(nominal[ok])>=0:ok&=nominal>=0
        else:
            ok&=nominal>=nominal[ok].max()-.05
        # Steering requires an extra margin over the straight option.
        if np.any(ok&(l==0)):ok&=(l==0)
        ok&=slack>=np.max(slack[ok])-.30
        r=np.argmin(np.where(ok,F+cost,np.inf))
        if name=='noH38':a[name]=int(r)
        else:a[name]=int(np.argmin(np.where(ok&(F<=F[r]+1e-8),F+cost+H,np.inf)))
    return a
if __name__=='__main__':
 import pandas as pd
 x=pd.read_csv('replay.csv');a=pd.read_csv('proposals.csv')
 out=[]
 for r in x[x.strategy=='protected'].itertuples():
    info=r._asdict();del info['Index']
    q=x[(x.uid==r.uid)&(x.eid==r.eid)&(x.wait==r.wait)&(x.split==r.split)]
    record=q[q.strategy=='record'].iloc[0]
    if r.reason=='available':
        d=pd.read_csv(('confirm/' if r.split=='test' else '')+'tracks/'+r.uid+'.csv.gz')
        hist=d[d.f<=r.execute]
        choices=a[(a.uid==r.uid)&(a.eid==r.eid)&(a.wait==r.wait)&(a.split==r.split)].set_index('index').reindex(range(len(ACTIONS)))
        picks=select(hist,r.eid,r.threat,choices.F.notna().to_numpy(),choices.F.to_numpy(),choices.H.to_numpy(),choices.rear_ok.fillna(0).to_numpy().astype(bool))
    else:picks={k:-1 for k in ['margin','noH38','strong','simple','unguarded','brake38']}
    for k,ix in picks.items():
        chosen=choices.loc[ix] if ix>0 else record
        row=dict(info,strategy=k,index=ix,b=ACTIONS[max(0,ix),0],lat=ACTIONS[max(0,ix),1],active=int(ix>0))
        for c in ('hit','at','object','min_gap'):row[c]=chosen[c]
        out.append(row)
 y=pd.concat([x,pd.DataFrame(out)])
 y.to_csv('prototype.csv',index=False)
 for wait in [7,4,11]:
    print(wait)
    for split,d in y[y.wait==wait].groupby('split'):
        z=d.pivot(index=['uid','eid'],columns='strategy',values='hit')
        print(split,[(k,int(z[k].sum()),int(((z[k]==1)&(z.record==0)).sum())) for k in z if k in ['record','aeb','margin','strong','simple','unguarded','brake38']])
