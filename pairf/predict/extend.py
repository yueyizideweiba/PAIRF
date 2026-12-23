"""Run the same candidate replay for additional checkpoints. Run after replay.py prepare."""
from replay import *
from multiprocessing import get_context
def worker(j):
    for name in names:
        mode,seed=name[:-2],int(name[-2:])
        path=cache/(name+'_scores');path.mkdir(exist_ok=True)
        for i,((ds,r),t) in enumerate(orig.groupby(['ds','r'])):
            if i%n!=j:continue
            f=path/f'{ds}_{r}.csv.gz'
            if f.exists():continue
            z=calculate(ds,r,t,mode,seed)
            temp=f.with_suffix('.part')
            z.to_csv(temp,index=False,compression='gzip')
            temp.replace(f)
if __name__=='__main__':
    orig=cases()
    names=sys.argv[1:] or ['axis41','axis53','single37','history37','current_axis37']
    n=int(os.environ.get('PAIR_WORKERS',6))
    with get_context('fork').Pool(n) as pool:pool.map(worker,range(n))
    for name in names:
        path=cache/(name+'_scores')
        z=pd.concat([pd.read_csv(p) for p in sorted(path.glob('*.csv.gz'))],ignore_index=True)
        keys=['ds','r','e','f','action']
        assert len(z)==len(orig)
        z=z.set_index(keys).loc[pd.MultiIndex.from_frame(orig[keys])].reset_index()
        for k in ['hit','new','road']:np.testing.assert_array_equal(z[k],orig[k])
        z.to_csv(here/f'replay_{name}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
