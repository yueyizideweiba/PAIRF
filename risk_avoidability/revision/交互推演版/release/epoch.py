"""Compare temporal decomposition and marginal peaks over identical
vehicle pairs, delays and timestamps. Uses road geometry and observed states.
Never given the simulation's actual follower type, delays or future paths."""
from pathlib import Path
import json,copy
def build():
    src=Path('predict27.py').read_text()
    s=src[:src.index('    immediate =')]+'''    immediate = True
    extended = True
'''+src[src.index('    # Diagnose repeated'):src.index('    d = np.stack(')]
    s+='''    cube=np.stack([maxgap(*positions[i], *positions[j]) for i,j in pairs],axis=-1)
    d=cube.min(axis=0)
'''
    s+=src[src.index('    risk ='):src.index('    N =')].replace('x[-1,','x[64,')
    s+='''    gap=cube[:,:,:,len(refs)-1:]
    rj=.5*(gap<=0.)+.5*np.clip(1.-gap,0.,1.)
    # Per response, only coordinates whose risk can change across eligible actions.
    active=np.ptp(rj[:,:,ok],axis=2,keepdims=True)>1.e-9
    atom=rj*active
    base=atom[:,:,[0],:]
    C=np.minimum(atom,base).max(axis=(0,3))
    X=np.maximum(atom-base,0.).max(axis=(0,3))
    R=atom.max(axis=(0,3))
    assert np.all(R<=C+X+1e-10) and np.all(C+X-R<=np.minimum(C,X)+1e-10)
    N=C.mean(0);P=X.mean(0);D=R.mean(0)
    # Same risk locations as temporal scores. Integrate time *before* pairing.
    marginal=atom.max(axis=0)
    earlier=np.minimum(marginal,marginal[:,0:1]).max(-1).mean(0)+np.maximum(marginal-marginal[:,0:1],0).max(-1).mean(0)
    V=dict(ego=0.,noP=N,full=N+P,direct=D,early=earlier)[mode]
    J=F+fee+V
    k=int(np.where(ok,J,np.inf).argmin())
    if not active.any() or mode=='ego':k=r
    assert ok[k]
    return float(levels[k]),dict(k=k,r=r,F=F.tolist(),N=N.tolist(),P=P.tolist(),D=D.tolist(),before=earlier.tolist(),eligible=ok.tolist(),cost=fee.tolist())
'''
    Path('temporal.py').write_text(s)
    Path('compare.py').write_text(Path('merge.py').read_text().replace('from predict27 import choose','from temporal import choose'))
    x=Path('audit.py').read_text().replace('from predict27 import choose','from temporal import choose').replace("('repeat','check')","('revisit','blind')").replace("['full','direct','noP','ego']","['full','direct','noP','ego','early']")
    Path('trace.py').write_text(x)
def cases():
    pool={k:v for k,v in json.load(open('check.json')).items() if v['case']=='left'}
    Path('revisit.json').write_text(json.dumps(pool,indent=1))
    spec={}
    for law in ['lin','sat']:
        for i,(shift,lag,trail) in enumerate([(-37,6,16),(-36,11,19),(-34.5,8,21),(-33.5,9,14),(-32,11,21),(-30.5,6,15),(-29.5,10,17),(-28,8,22)]):
            x=copy.deepcopy(pool['left_'+law+'_0'])
            x['delay']=[lag,trail]
            x['poses'][3][1]=shift
            x['poses'][4][1]=shift-1.
            spec[f'grid_{law}_{i}']=x
    Path('blind.json').write_text(json.dumps(spec,indent=1))
if __name__=='__main__':build();cases()
