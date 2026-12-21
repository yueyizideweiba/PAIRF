"""Short rear gaps and large closing speeds. Unchanged controller and dynamics."""
from interaction import *

def crowded(kind):
    q=conditions(kind,96,58271+(kind=='cross'))
    rng=np.random.default_rng(58301+(kind=='cross'))
    q.bg=rng.uniform(6,16,len(q))
    q.db=rng.uniform(1,4,len(q))
    q.lag=.8
    q.brake=rng.uniform(3.,6.,len(q))
    if kind=='merge':q.fg=rng.uniform(24.,32.,len(q))
    return q

if __name__=='__main__':
    net=J.PredictorQTP(str(ROOT/'full_37.pt'));net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    for kind in ['merge','cross']:
        p=crowded(kind)
        rows=[];traces=[]
        for k in range(0,len(p),48):
            a,b=simulate(net,cal,kind,p.iloc[k:k+48],.7)
            rows.append(a);traces.append(b)
        d=pd.concat(rows)
        print(d.groupby('policy')[['ego','front','rear','other','background','contact','changed']].sum().to_string(),flush=True)
        d.to_csv(out/f'interaction_stress_{kind}.csv.gz',index=False)
        pd.concat(traces).drop(columns=['run']).to_csv(out/f'interaction_stress_{kind}_trace.csv.gz',index=False)
