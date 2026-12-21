"""Four independent repeated controls for the normalization sensitivity case."""
import json,os,sys,gzip
from pathlib import Path
import numpy as np,pandas as pd
B=Path(__file__).resolve().parent
methods=['matched','without']
def simulate(kind):
    from fast5 import setup
    setup()
    import audit9
    sys.modules['pairs5']=audit9
    if kind=='pilot':
        sys.path.insert(0,str(B/'pilot'))
        target=B/'pilot'
    else: target=B
    import local27 as q
    j=6387
    tr=target/'traces';tr.mkdir(exist_ok=True)
    os.environ['TRACE17']=str(tr)
    expected=json.loads((Path('pilot' if kind=='pilot' else 'results')/'6387_pair_idm.json').read_text())
    for m in methods:
        out=q.trial(j,m,'idm')
        for col in ('steps','hit','goal','road','events','used','close','stats','decisions'):
            assert expected[m][col]==out[col],(kind,m,col)
        path=tr/f'{j}_idm_{m}.npz'
        with np.load(path) as f:data={k:f[k] for k in f.files}
        # Zero non-physical padded slots only, for rigorous repeatability.
        u=data['trace'];absent=u[:,:,0]==-10000
        assert np.all(u[:,:,1][absent]==-10000)
        u[:,:,4][absent]=0.;u[:,:,10][absent]=1
        np.savez_compressed(path,**data)
        print('verified',kind,m,flush=True)
def sep(a,b):
    dx,dy=(a[:,:2]-b[:,:2]).T
    c=np.abs(np.cos(a[:,4]-b[:,4]));s=np.abs(np.sin(a[:,4]-b[:,4]))
    def side(u,v):
        p=np.cos(u[:,4]);q=np.sin(u[:,4])
        return np.maximum(abs(dx*p+dy*q)-.5*(u[:,5]+c*v[:,5]+s*v[:,6]),
                          abs(dx*q-dy*p)-.5*(u[:,6]+s*v[:,5]+c*v[:,6]))
    return np.maximum(side(a,b),side(b,a))
def audit():
    report=[]
    for kind,target in [('fixed',B),('pilot',B/'pilot')]:
        expected=next(v for j,_,_,v in map(json.loads,gzip.open(target/'records.jsonl.gz','rt')) if j==6387) if (target/'records.jsonl.gz').exists() else json.loads((Path(os.getenv('HOME25','/dev/shm/pub27'))/'results/6387_pair_idm.json').read_text())
        x,y=[np.load(target/'traces'/f'6387_idm_{m}.npz') for m in methods]
        k=int(x['ego']);assert int(y['ego'])==k and np.array_equal(x['off'],y['off'])
        ca,cb=[json.loads(str(q['commands'])) for q in (x,y)]
        first=next(i for i,z in enumerate(ca) if z and z['matched'][2]!=z['without'][2])
        assert ca[:first+1]==cb[:first+1]
        a,b=x['trace'],y['trace']
        assert len(a)==expected['matched']['steps']+1 and len(b)==expected['without']['steps']+1
        T=min(len(a),len(b));a,b=a[:T],b[:T]
        np.testing.assert_array_equal(a[:first+1],b[:first+1])
        alive=(a[:,:,10]==0)&(a[:,:,0]>-9000)&(b[:,:,10]==0)&(b[:,:,0]>-9000)
        alert=np.linalg.norm(a[:,:,:2]-b[:,:,:2],axis=-1)>1e-5
        changes={j:np.flatnonzero(alert[:,j]&alive[:,j]) for j in [k,0,1]}
        for m,track in zip(methods,(a,b)):
            raw=expected[m]
            ts=np.flatnonzero(alive[:,0]&alive[:,1]&(np.arange(T)>0)&(np.arange(T)<expected['without']['events'].get('0-1',T)))
            gap=sep(track[ts,0],track[ts,1])
            logged={(t,u,v):g for t,u,v,g in raw['close']}
            np.testing.assert_allclose(gap.clip(0,1.5),[logged.get((t,0,1),1.5) for t in ts],atol=3e-5)
            row=dict(scale=kind,method=m,ego=int(a[0,k,8]),follower=int(a[0,0,8]),other=int(a[0,1,8]),command=first,
               first_ego=changes[k][0] if len(changes[k]) else -1,first_follower=changes[0][0] if len(changes[0]) else -1,
               first_other=changes[1][0] if len(changes[1]) else -1,speed=float(np.linalg.norm(track[first,k,2:4])),proposal=int(ca[first][m][2]),
               min_gap=float(gap.min()),min_frame=ts[gap.argmin()],frames_lt_1=int(sum(gap<1)),common_end=ts[-1],
               contact01=raw['events'].get('0-1',-1),contact24=raw['events'].get('2-4',-1),goal=raw['goal'],steps=raw['steps'])
            report.append(row)
    frame=pd.DataFrame(report)
    path=B/'trace6387.csv'
    if '--replay' in sys.argv:assert path.read_text()==frame.to_csv(index=False,float_format='%.10g')
    else:path.write_text(frame.to_csv(index=False,float_format='%.10g'))
    print(frame.to_string(index=False))
if __name__=='__main__':
    if sys.argv[1] in ('fixed','pilot'):simulate(sys.argv[1])
    else:audit()
