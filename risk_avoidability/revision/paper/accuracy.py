"""Repeat matching on all original decisions, using four times as many Sobol draws."""
from paired_study import *

def record(ds,rid,rows,n):
    parts=[p for e,r,pp in rows for p in pp]
    results=[]
    for j in range(0,len(parts),128):
        es,os,pr,gt,k=zip(*parts[j:j+128])
        s,_=inputs(es,os,pr)
        q,h=[expand(z[:,:,0]).clip(0,1).astype(float) for z in quadrature(s,[[0,0]],n,transitions=True)]
        sat=sat_margin(es,os,gt,ts)<=0
        results.extend(zip(q,h,sat))
    it=iter(results)
    for e,r,parts in rows:
        x,h,sat=[np.stack(v,-1) for v in zip(*(next(it) for p in parts))]
        a=choose(x)['selected']
        b=choose(x,added=h)['selected']
        yield ds,rid,e,r['frame'],a,b,h[:,a].max(),sat[:,a].any(),(sat[:,a]>sat[:,0]).any(),sat[:,b].any(),(sat[:,b]>sat[:,0]).any()
if __name__=='__main__':
    out=[v for p in files() for v in record(*pickle.loads((tmp/p.stem).read_bytes()),1024)]
    z=pd.DataFrame(out,columns='ds r e f net event H net_hit net_new event_hit event_new'.split())
    z.to_csv(here/'study/accuracy.csv.gz',index=False)
    print(len(z),(z.net!=z.event).sum(),z[['net_hit','event_hit','net_new','event_new']].sum(),flush=True)
