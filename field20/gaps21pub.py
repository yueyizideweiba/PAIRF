"""Evaluate recorded clearances at a fixed paired horizon, separately for every pair.
Distances >= 1.5 m have score 0 as in the published margin. Do not reinterpret
the diagnostic as the simulator's contact flag."""
from summary21pub import *
def peaks(q,ego,t):
    d={}
    for when,i,j,g in q['close']:
        if when>t or ((q['ego'] in (i,j))!=ego):continue
        assert i<j and g>=0
        d[i,j]=max(d.get((i,j),0.),1. if g==0 else max(0,.5*(1-g/1.5)))
    return d
def effect(q,z,h,t,ego):
    a,b,c=(peaks(y,ego,t) for y in (q,z,h))
    diff={p:a.get(p,0.)-b.get(p,0.) for p in set(a)|set(b)}
    add=lambda u:max([0.]+[x-c.get(p,0.) for p,x in u.items()])
    return [max([0.]+list(diff.values())),max([0.]+[-d for d in diff.values()]),sum(diff.values()),add(a),add(b)]
def run():
    rows=[]
    for fn in ['records','smarttraffic']:
        for z in map(json.loads,gzip.open(D/(fn+'.jsonl.gz'),'rt')):
            v=z[-1]
            if 'hit' not in v['matched']:continue
            q=v['matched'];t=min(y['steps'] for y in v.values() if y['method']!='hybrid')
            for ref in ['without','ego','bypass']:
                b=v[ref]
                for who in ['ego','other']:
                    rows.append([q['j'],q['bg'],t,ref,who,*effect(q,b,v['bypass'],t,who=='ego')])
    x=pd.DataFrame(rows,columns='j bg steps reference scope max_rise max_drop net max_vs_h baseline_vs_h'.split())
    x['increment_delta']=x.max_vs_h-x.baseline_vs_h
    print(x.groupby(['bg','reference','scope'])[['max_rise','max_drop','net','increment_delta']].mean().round(6).to_string())
    x.to_csv(D/'clearance.csv',index=False)
if __name__=='__main__':run()
