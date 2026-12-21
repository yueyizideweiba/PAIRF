"""Verify first divergence in raw PDM commands and compare background SAT distances."""
import json,os,sys,gzip,time
from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
sys.path.append(str(D.parent/'public'))
from trace25 import clean_padding
from geometry25 import active,sat
from summary25 import first, near
out=Path(os.environ.get('HOME25','/dev/shm/pub25w'))
traces=D/'traces'
def export(j,r):
    import local25 as q
    traces.mkdir(exist_ok=True)
    os.environ['TRACE17']=str(traces)
    for m in ('matched','dmax'):
        dst=traces/f'{j}_idm_{m}.npz'
        if dst.exists():continue
        a=q.trial(j,m,'idm')
        for key in ('steps','events','hit','road','goal','used','decisions','close'):
            assert a[key]==r[m][key],(j,m,key)
        clean_padding(dst)
    print(j,'verified',flush=True)
def verify(j,r,t):
    q=[np.load(traces/f'{j}_idm_{m}.npz') for m in ('matched','dmax')]
    k=int(q[0]['ego'])
    ca,cb=[json.loads(str(f['commands'])) for f in q]
    a,b=[f['trace'] for f in q]
    div=next(i for i,z in enumerate(ca) if z and z['matched'][2]!=z['dmax'][2])
    assert ca[:div+1]==cb[:div+1]
    np.testing.assert_array_equal(a[:div+1],b[:div+1])
    t=min(len(a)-1,len(b)-1,t);a,b=a[:t+1],b[:t+1]
    ok=active(a)&active(b);ok[0]=False
    diff=np.linalg.norm(a[:,:,:2]-b[:,:,:2],axis=-1)
    ego=diff[ok[:,k],k].max(initial=0.)
    ok[:,k]=False
    npc=diff[ok].max(initial=0.)
    relevant=set()
    for m in r:
        for f,i,l,d in r[m]['close']:
            if f<=t and ok[f,i] and ok[f,l]:relevant.add((i,l))
    delta=0.
    for i,l in relevant:
        good=ok[:,i]&ok[:,l]
        for v,m in [(a,'matched'),(b,'dmax')]:
            good&=(abs(v[:,i,7]-v[:,l,7])<3)&(np.arange(t+1)<r[m]['events'].get(f'{i}-{l}',t+1))
        if not good.any():continue
        for v,m,sign in [(a,'matched',1),(b,'dmax',-1)]:
            g=sat(v[good,i],v[good,l]).clip(0,1.5)
            expected={f:d for f,ii,jj,d in r[m]['close'] if (ii,jj)==(i,l)}
            np.testing.assert_allclose(g,[expected.get(f,1.5) for f in np.flatnonzero(good)],atol=3e-5,rtol=0)
            delta+=sign*.05*np.sum(1-g/1.5)
    return dict(j=j,first_frame=div,max_ego_m=ego,max_npc_m=npc,common_valid_delta_s=delta)
if __name__=='__main__':
    if '--check' in sys.argv:
        refs=pd.read_csv(D/'pairs.csv').groupby('j').common_t.min().to_dict()
        rows=[verify(j,r,refs[j]) for j,r in map(json.loads,gzip.open(D/'worst.jsonl.gz','rt')) if 'identical' not in r['dmax']]
        print(pd.DataFrame(rows))
        text=pd.DataFrame(rows).to_csv(index=False,float_format='%.10g')
        if '--save' in sys.argv:(D/'geometry.csv').write_text(text)
        else:assert (D/'geometry.csv').read_text()==text
    else:
        from fast5 import setup
        setup()
        import audit9
        sys.modules['pairs5']=audit9
        while True:
            files=sorted((out/'results').glob('*_worst_idm.json'))
            for f in files:
                r=json.loads(f.read_text());j=r['matched']['j']
                if 'identical' not in r['dmax'] and not (traces/f'{j}_idm_dmax.npz').is_file():export(j,r)
            if len(files)==106:break
            time.sleep(5)
