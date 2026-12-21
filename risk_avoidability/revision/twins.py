"""Two counterfactual crossing worlds, continuous collision test, finite control library."""
import itertools,json
import numpy as np
from pathlib import Path

def library():
    seq=np.array(list(itertools.product([-4.,-2.,0.,2.],repeat=7)))
    a=np.c_[np.zeros(len(seq)),seq]
    return a[(abs(np.diff(a,axis=1))<=2).all(1)]

def displacement(a,t):
    # Integrate piecewise linear acceleration from speed 14 m/s. Speed stays positive.
    j=2*np.diff(a,axis=1)
    jumps=np.diff(j,axis=1,prepend=np.zeros((len(j),1)))
    return 14*t+jumps@(np.maximum(t[None]-np.arange(7)[:,None]*.5,0)**3/6)

def prefixes(actions,safe):
    return [len(set(map(tuple,actions[safe[0],:i])) & set(map(tuple,actions[safe[1],:i]))) for i in range(8)]

def crossing(a,gap,acc):
    # y=-gap+10t ± acc*t²/2. Exact conflict-zone entry and exit times.
    distances=gap+np.array([-3.2,3.2])
    window=2*distances/(10+np.sqrt(100+2*np.array([[acc],[-acc]])*distances))
    assert window.max()<3.5 and 10-acc*3.5>0
    return displacement(a,window.flatten()).reshape(len(a),2,2)

def run():
    Path('revision/results').mkdir(exist_ok=True)
    a=library()
    rows=[];n=0;solvable=0
    for acc in [1.,1.5,2.,2.5]:
        for gap in np.arange(14,26,.5):
            if -gap+35-acc*3.5**2/2<=3.2:continue
            interval=crossing(a,gap,acc)
            for d in np.arange(22,37,.5):
                n+=1
                masks=((interval[:,:,0]>d+3.2)|(interval[:,:,1]<d-3.2)).T
                if not masks.any(1).all():continue
                solvable+=1
                if masks.all(0).any():continue
                p=prefixes(a[:,1:],masks)
                last=max(i for i,v in enumerate(p) if v)
                options=[{tuple(a[j,1:last+1]):int(j) for j in np.flatnonzero(z)} for z in masks]
                common=sorted(set(options[0]) & set(options[1]))[0]
                witness=[m[common] for m in options]
                assert np.array_equal(masks[:,witness],np.eye(2,dtype=bool))
                rows.append(dict(ego_distance=d,other_distance=gap,acc=acc,counts=masks.sum(1).tolist(),
                                 prefix_count=p,last=last*.5,witness=witness))
    case=max(rows,key=lambda r:(r['last'],min(r['counts'])))
    root=Path('revision/results')
    (root/'twins.json').write_text(json.dumps(dict(n_actions=len(a),n=n,solvable=solvable,n_pairs=len(rows),example=case,all_pairs=rows),indent=2))
    t=np.arange(351)/100
    y=-case['other_distance']+10*t+np.array([[1.],[-1.]])*case['acc']*t**2/2
    z=case['witness']
    xx=displacement(a[z],t)-case['ego_distance']
    contacts=(np.abs(xx[:,None])<=3.2)&(np.abs(y[None])<=3.2)
    np.savez(root/'twin.npz',t=t,y=y,x=xx,control=a[z],contacts=contacts)
    print(len(a),n,solvable,len(rows),case,a[z])

def refine():
    """Re-check the incompatible pairs on a superset of the original actions."""
    root=Path('revision/results')
    cases=json.loads((root/'twins.json').read_text())
    a=np.zeros((1,1))
    for _ in range(7):
        a=np.concatenate([np.c_[b,np.full(len(b),v)] for v in range(-4,3)
                          if len(b:=a[abs(a[:,-1]-v)<=2])])
    results=[]
    for r in cases['all_pairs']:
        q=crossing(a,r['other_distance'],r['acc'])
        d=r['ego_distance']
        masks=((q[:,:,0]>d+3.2)|(q[:,:,1]<d-3.2)).T
        def common(i):
            return len(np.intersect1d(*[np.unique((a[m,1:i+1]+4)@(7**np.arange(i))) for m in masks]))
        shared=bool(masks.all(0).any())
        last=7 if shared else next(i-1 for i in range(1,8) if not common(i))
        results.append(dict(ego_distance=d,other_distance=r['other_distance'],acc=r['acc'],
                           before=r['last'],after=last*.5,shared=shared))
    (root/'refined.json').write_text(json.dumps(dict(actions=len(a),pairs=results),indent=2))
    print(len(a),sum(r['shared'] for r in results),np.unique([r['after'] for r in results],return_counts=True))
    print([r for r in results if all(cases['example'][k]==r[k] for k in ('acc','ego_distance','other_distance'))])
if __name__=='__main__':run();refine()
