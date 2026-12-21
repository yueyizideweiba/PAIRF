"""Natural interaction subset. No future frame or controller result in selection."""
import gzip,json,sys,numpy as np,pandas as pd
from pathlib import Path
def screen(i):
    a=json.load(gzip.open(f'raw/{i:03d}.json.gz'))
    k=a['metadata']['sdc_track_index']
    def now(x):
        return np.array([x['position'][0][u] for u in ['x','y','z']]+[x['velocity'][0][u] for u in ['x','y']])
    e=now(a['objects'][k]);v=np.linalg.norm(e[3:])
    count=0;near=[]
    for j,x in enumerate(a['objects']):
        if not x['valid'][0] or j==k or x['type']!='vehicle':continue
        z=now(x);d=z-e;r=np.linalg.norm(d[:2])
        if abs(d[2])>2.5 or r>50 or np.linalg.norm(z[3:])<1:continue
        count+=1
        t=-d[:2]@d[3:]/max(1e-6,d[3:]@d[3:])
        m=np.linalg.norm(d[:2]+t*d[3:])
        if .1<t<=5 and m<5 and r-m>1:near.append((m,t,j))
    m,t,j=min(near) if near else (np.nan,np.nan,-1)
    return [i,a['scenario_id'],k,v,count,len(near),m,t,j,v>=2 and count>=2 and bool(near)]
if __name__=='__main__':
    lo,hi=map(int,sys.argv[1:3])
    tab=pd.DataFrame([screen(i) for i in range(lo,hi)],columns='j scenario ego speed moving close distance t other included'.split())
    print(len(tab),tab.included.sum(),tab.included.groupby(tab.j//108).sum())
    tab.to_csv(Path(__file__).parent/'study/nine'/f'screen_{lo}.csv',index=False)

