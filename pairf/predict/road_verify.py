"""Reconstruct every road mask from observed poses and the road polygons, before scoring."""
from replay import *
from multiprocessing import get_context
def audit(job):
    ds,r=job
    z=base[(base.ds==ds)&(base.r==r)]
    a=np.load(cache/f'{ds}_{r}.npz')
    es=state(a['eg'])
    assert len(es)*20==len(z)
    area=geometry(ds,r)[0]
    bits=[]
    for j in range(0,len(es),12):
        obs=es[j:j+12]
        bits.append(m.road_test(obs,m.poses(obs),area)[0])
    ok=np.concatenate(bits)
    mismatch=np.count_nonzero(ok.ravel()!=z.road.values)
    print(ds,r,mismatch,flush=True)
    return dict(dataset=ds,recording=r,starts=len(es),feasible_straight=int(ok[:,0].sum()),
                road_valid=int(ok.sum()),mismatches=mismatch)
if __name__=='__main__':
    base=pd.read_csv(here/'replay_axis37.csv.gz')
    jobs=list(base.groupby(['ds','r']).groups)
    assert len(jobs)==78
    with get_context('fork').Pool(int(os.environ.get('PAIR_WORKERS',6))) as pool:
        rows=list(pool.imap_unordered(audit,jobs))
    z=pd.DataFrame(rows).sort_values(['dataset','recording'])
    z.to_csv(here/'road_verify.csv',index=False)
    assert z.mismatches.sum()==0
    print(z.sum(numeric_only=True))
