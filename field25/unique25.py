"""Rebuild target-centric test features from source records and remove repeated queries."""
import os
from pathlib import Path
import road_data as rd
import checknet5 as c
import tempfile
import inspect
from multiprocessing import Pool
import pandas as pd
here=Path(__file__).resolve().parent
if __name__=='__main__':
 p=pd.read_csv(c.out/'accuracy3.csv.gz')
 cols=['model','ds','r','f','id']
 assert p.groupby(cols)[['off0','off1','ade1','fde1']].nunique().max().max()==1
 q=p.drop_duplicates(cols)
 print(q.groupby(['site','model']).agg(n=('id','size'),off0=('off0','mean'),off1=('off1','mean'),ade0=('ade0','mean'),ade1=('ade1','mean'),fde1=('fde1','mean')).round(6), flush=True)
 with tempfile.TemporaryDirectory(prefix="pairf25-",dir=os.getenv('TMPDIR','/dev/shm')) as folder:
    rd.root=Path(folder)
    jobs=[(ds,int(r),'test') for ds,r in q.groupby(['ds','r']).groups]
    print(len(jobs), flush=True)
    os.environ['PAIR_FROZEN_AXES']='1'
    with Pool(3) as pool:pool.map(rd.build,jobs,chunksize=1)
    src=inspect.getsource(c.run_check.__wrapped__).replace("pd.read_csv(out/'accuracy3.csv.gz')","q").replace("root.parent/'source5'","rd.root").replace("out/'gate5.csv'","here/'unique25.csv'")
    env=dict(vars(c),rd=rd,q=q,here=here)
    exec(src,env)
    env['run_check']()
