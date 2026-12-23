"""Audit the no-future entry point on all 78 recordings. Use after replay.py prepare."""
from replay import *
from pairf_inference import decide
from multiprocessing import get_context
def verify(job):
    (ds,r),z=job
    a=np.load(cache/f'{ds}_{r}.npz')
    # Read selected arrays, omitting the gt entry completely.
    c={k:a[k] for k in ('target','x','m','R','pos','v','social','direction','gate')}
    c['msk']=c.pop('m')
    idx,eg=a['idx'],a['eg']
    area=geometry(ds,r)[0]
    out=[]
    for j in range(0,len(eg),24):
        ix=(idx>=j)&(idx<j+24)
        b=decide(eg=eg[j:j+24],idx=idx[ix]-j,area=area,**{k:u[ix] for k,u in c.items()})
        out.append(b)
    z=z.reset_index(drop=True)
    val=np.concatenate([o['valid'] for o in out])
    np.testing.assert_array_equal(np.concatenate([o['road'] for o in out]).ravel(),z.road)
    errors={}
    for k in ('w','wp','h','hp'):
        x=np.concatenate([o[k] for o in out]).ravel()
        errors[k]=np.max(np.abs(x-z[k].values))
        np.testing.assert_allclose(x,z[k],rtol=2e-6,atol=2e-7)
    ref=z.iloc[::20].loc[val,['e','f']].reset_index(drop=True)
    ref['recording']=ds+'_'+str(r)
    ref=ref.merge(actual,on=['recording','e','f'],validate='one_to_one',how='left')
    for k,col in [('selected','a'),('grade','grade'),('reference','r')]:
        x=np.concatenate([o[k] for o in out])
        assert (x[~val]==-1).all()
        np.testing.assert_array_equal(x[val],ref[col])
    print(ds,r,len(eg),val.sum(),flush=True)
    return dict(dataset=ds,recording=r,n=len(eg),n_valid=val.sum(),mismatch=0,**errors)
if __name__=='__main__':
    actual=pd.read_csv(here/'selected.csv.gz').query('model=="axis37"')
    base=pd.read_csv(here/'replay_axis37.csv.gz')
    with get_context('fork').Pool(int(os.environ.get('PAIR_WORKERS',4))) as pool:
        rows=list(pool.imap_unordered(verify,base.groupby(['ds','r'])))
    z=pd.DataFrame(rows).sort_values(['dataset','recording'])
    assert (len(z),z.n.sum(),z.n_valid.sum())==(78,16757,11241)
    z.to_csv(here/'inference_test.csv',index=False)
    print(z[['w','wp','h','hp']].max())
