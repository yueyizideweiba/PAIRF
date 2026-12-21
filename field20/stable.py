"""Use upstream formula on the central normal interval. Save a diff; do not modify checkout."""
from official import *
import inspect,difflib
import collision_probability_estimation.torch_impl.coll_trajectories as ct
def stabilize():
    old=inspect.getsource(so.point_collvol_analytic)
    pos='    # Gaussian quadrature integration'
    assert old.count(pos)==1
    revised=old.replace(pos,'''    # Only the standard normal integration abscissas are limited.
    # Slope/intercept remain those of the unmodified polygon edges.
    x_low = x_low.clamp(-8., 8.)
    x_high = x_high.clamp(-8., 8.)
'''+pos)
    (work.parent.parent/'tum_interval.diff').write_text(''.join(difflib.unified_diff(old.splitlines(True),revised.splitlines(True))))
    ns=vars(so).copy()
    exec(revised,ns)
    ct.point_collvol_analytic=ns['point_collvol_analytic']
if __name__=='__main__':
    stabilize()
    for f in sorted(site.glob('*_*'))+sorted(tmp.glob('*_*')):
        dest=work/(f.name+'.stable')
        if dest.exists():continue
        rows=fetch(f)
        vals=[]
        for e,t,p in rows:vals.append([e,t['frame'],*official(p,audit=True)])
        pd.DataFrame(vals,columns='e f stable calls low high'.split()).to_csv(dest,index=False)
        print(f.name,len(vals),np.array(vals)[:,3:].sum(0),flush=True)
