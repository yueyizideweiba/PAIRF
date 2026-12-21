from maneuver import *
import multiprocessing as mp
def worker(file):
    target=out/(file.name+'.csv.gz')
    if target.exists():return
    ds,r,rows=pickle.loads(file.read_bytes())
    result=run(ds,r,rows)
    result.to_csv(target,index=False)
    print(ds,r,len(result),flush=True)
if __name__=='__main__':
    with mp.Pool(4) as pool:
        pool.map(worker,sorted(tmp.glob('*_*'))+sorted(Path('/tmp/pair_field_locations').glob('*_*')),chunksize=1)
