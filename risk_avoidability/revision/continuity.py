"""Independent continuous-control check for the two crossing worlds, fixed lane only.
The longitudinal displacement is an affine map of the acceleration knots.
Maximize worst signed clearance across the two choices of crossing order per world.
"""
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog

ROOT=Path('revision/results')
def matrices(n,amin,jerk):
    dt=3.5/n
    eye=np.eye(n)
    da=np.diff(eye,axis=0,prepend=np.zeros((1,n)))
    # integral of linearly interpolated acceleration up to a knot
    vel=dt*(np.tril(np.ones((n,n)))-.5*eye)
    rows=np.vstack((da,-da,-vel))
    ub=np.r_[np.full(2*n,dt*jerk),np.full(n,14.)]
    allrows=np.zeros((2*len(rows),2*n+1))
    allrows[:len(rows),:n]=allrows[len(rows):,n:2*n]=rows
    # The ranges used here keep speed positive at all instants, even at full ramp braking.
    ramp=min(3.5,-amin/jerk)
    assert 14-.5*jerk*ramp**2+(3.5-ramp)*amin>0
    def impact(t):
        z=np.maximum(t-dt*np.arange(n+1),0.)**3/(6*dt)
        return (z[:-1]-z[1:])@da
    eq=np.c_[eye,-eye,np.zeros(n)]
    bounds=[(amin,2.)]*(2*n)+[(None,None)]
    return allrows,np.tile(ub,2),eq,bounds,impact

def check(r,n,sys):
    A,b,E,bounds,impact=sys
    d,g,a=r['ego_distance'],r['other_distance'],r['acc']
    time=2*(g+np.array([-3.2,3.2]))/(10+np.sqrt(100+2*np.array([[a],[-a]])*(g+np.array([-3.2,3.2]))))
    # Separate entry-before and exit-after constraints. Touching counts as contact.
    rows=np.zeros((2,2,2*n+1)); rhs=np.empty((2,2))
    for i,j in product(range(2),repeat=2):
        t=time[i,j]
        s=1-2*j
        rows[i,j,i*n:(i+1)*n]=-s*impact(t)
        rows[i,j,-1]=1.
        rhs[i,j]=s*(14*t-d)-3.2
    cost=np.r_[np.zeros(2*n),-1.]
    def best(k):
        val=-np.inf
        for i,j in product(range(2),repeat=2):
            result=linprog(cost,np.vstack((A,rows[0,i],rows[1,j])),np.r_[b,rhs[0,i],rhs[1,j]],
                           E[:k],np.zeros(k),bounds=bounds,method='highs')
            if not result.success: raise ValueError(result.message)
            val=max(val,-result.fun)
        return val
    full=best(n)
    tol=1e-7
    if full>tol:return full,3.5
    lo,hi=0,n
    while hi-lo>1:
        mid=(lo+hi)//2
        if best(mid)>tol:lo=mid
        else:hi=mid
    return full,lo*3.5/n

if __name__=='__main__':
    payload=json.loads((ROOT/'twins.json').read_text())
    rows=[]
    for n in [7,14,35]:
        system=matrices(n,-4.,4.)
        for r in payload['all_pairs']:
            full,last=check(r,n,system)
            assert last+1e-9>=r['last']
            rows.append(dict(n=n,d=r['ego_distance'],g=r['other_distance'],acc=r['acc'],original=r['last'],
                             margin=full,last=last,example=r==payload['example']))
        df=pd.DataFrame(rows)
        df.to_csv(ROOT/'continuous.csv',index=False)
        z=df[df.n==n]
        print(n,z['last'].value_counts(),z.margin.max(),z[z.example],flush=True)
