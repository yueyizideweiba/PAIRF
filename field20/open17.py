"""Use the same first-frame inclusion rule on a disjoint validation slice."""
from pathlib import Path
import pandas as pd,sys,json,gzip,hashlib,os,time
from screen9 import screen
from pufferlib.ocean.drive.drive import save_map_binary
D=Path(__file__).parent/'study/x17'
if __name__=='__main__':
 for start in range(5152,7712,640):
    p=D/f'screen_{start}.csv'
    if p.exists():continue
    for i in range(start,start+640):
        for _ in range(600):
            if Path(f'raw/{i}.json.gz').exists():break
            time.sleep(2)
        else:raise FileNotFoundError(i)
    tab=pd.DataFrame([screen(i) for i in range(start,start+640)],columns='j scenario ego speed moving close distance t other included'.split())
    for i in tab.query('included').j:
        out=Path(f'maps/validation/map_{i:06d}.bin')
        if not out.exists():
            a=json.load(gzip.open(f'raw/{i}.json.gz'))
            save_map_binary(a,str(out),i)
    print(start,tab.included.sum(),flush=True)
    tab.to_csv(p.with_suffix('.tmp'),index=False)
    p.with_suffix('.tmp').replace(p)

