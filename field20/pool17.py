from pathlib import Path
import os,sys,json,time,fcntl
import pandas as pd
from fast5 import setup
setup()
import audit9
sys.modules['pairs5']=audit9
D=Path(__file__).parent/'study/x17'
def run(group,methods,fun,folder):
    Path(folder).mkdir(exist_ok=True)
    for k in range(5152,7712,640):
        p=D/f'screen_{k}.csv'
        while not p.exists():time.sleep(1.)
        js=pd.read_csv(p).query('included').j.tolist()
        for j in js:
            for bg in ['idm','ppo']:
                lock=open(f'{folder}/{j}_{bg}_{group}.lock','w')
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                for m in methods:
                    f=Path(f'{folder}/{j}_{m}_{bg}.json')
                    if not f.exists():
                        row=fun(j,m,bg)
                        assert row['method']==m
                        f.with_suffix('.tmp').write_text(json.dumps(row))
                        f.with_suffix('.tmp').replace(f)
                        print(j,m,bg,row.get('hit'),row.get('goal'),flush=True)
                    else:row=json.loads(f.read_text())
                    if 'hit' not in row:break
                    for same,extra in row.get('reuse',{}).items():
                        s=Path(f'{folder}/{j}_{same}_{bg}.json')
                        if same in methods and not s.exists():
                            a=dict(row,method=same,identical=m,**extra)
                            a.pop('reuse')
                            s.with_suffix('.tmp').write_text(json.dumps(a));s.with_suffix('.tmp').replace(s)
if __name__=='__main__':
    group=sys.argv[1]
    if group=='smart':from smart5 import trial
    else:from public17 import trial
    run(group,sys.argv[2:],trial,'base17')

