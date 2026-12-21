"""Simulator positions and SAT separating distances, Waymo vector map, no fitted scale."""
from pathlib import Path
import numpy as np, os, json,gzip
base=Path(__file__).parent
def gap18(u,v):
    y=np.array([[np.cos(q[4]),np.sin(q[4])] for q in (u,v)])
    x=np.column_stack([-y[:,1],y[:,0]])
    r=np.vstack([y,x])
    span=(np.abs(r@y.T)@np.array([u[5],v[5]])+np.abs(r@x.T)@np.array([u[6],v[6]]))/2
    return (np.abs(r@(u[:2]-v[:2]))-span).max()
def data():
    d=base/'study/x17/tr18'
    a,b=[np.load(d/f'6643_ppo_{key}.npz') for key in ['aligned','remove']]
    k=int(a['ego']);off=a['off'];v=a['trace'];r=b['trace']
    assert np.array_equal(v[:4],r[:4]) and np.array_equal(off,b['off'])
    commands=json.loads(str(a['commands']))
    assert [t for t,l in enumerate(commands) if l and l['aligned'][2]!=l['remove'][2]]==[3]
    assert (v[0,[1,31,129,k],8]==[546,576,1014,1296]).all()
    g=np.array([[gap18(s[k],s[31]) for s in z]for z in [v,r]])
    return v,r,off,k,g
if __name__=='__main__':
    v,r,off,k,g=data()
    print(g[:,-7:]);print(v[[3,24],31], v[24,k],r[24,k])
    for t in [3,24]:
        print([(i,int(q[8]),q[:2].round(2),q[9]) for i,q in enumerate(v[t]) if 3<q[0]<31 and -5<q[1]<35 and q[-1]!=1])
