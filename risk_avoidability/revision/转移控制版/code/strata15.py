"""Descriptive public split by initial relative velocity, never by outcome."""
from evaluate15f import *
def build():
    selected=pd.read_csv(D/'screen_2592.csv').query('included')
    records=[]
    for r in selected.itertuples():
        a=json.loads(gzip.decompress((Path(os.environ['U'])/f'raw/{r.j}.json.gz').read_bytes()))
        def v(k):
            b=a['objects'][k]['velocity'][0]
            return np.array([b['x'],b['y']])
        x,y=v(r.ego),v(r.other)
        angle=np.degrees(np.arccos(np.clip(x@y/(np.linalg.norm(x)*np.linalg.norm(y)),-1,1)))
        assert np.linalg.norm(y)>=1 and np.isclose(np.linalg.norm(x),r.speed)
        tag='aligned' if angle<45 else 'opposite' if angle>135 else 'crossing'
        records.append([r.j,r.scenario,r.ego,r.other,r.close,r.moving,angle,tag])
    d=pd.DataFrame(records,columns='j scenario ego nearest close moving angle direction'.split())
    d.to_csv(D/'strata.csv',index=False)
    return d
def summarize():
    d=pd.read_csv(D/'strata.csv')
    with gzip.open(D/'public.jsonl.gz') as f:q=pd.DataFrame([json.loads(l) for l in f]).dropna(subset=['hit'])
    q=q.merge(d,on=['j','scenario','ego'],validate='many_to_one')
    assert len(q)==284*2*13
    masks={'all':q.close>=1,'multiple':q.close>=2,**{t:q.direction==t for t in ['aligned','opposite','crossing']}}
    rows=[];pairs=[]
    for name,mask in masks.items():
        for (bg,m),sub in q.loc[mask].groupby(['bg','method']):
            rows.append([name,bg,m,len(sub),int(sub.hit.sum()),int(sub.road.sum()),int(sub.goal.sum()),sub.comp.mean(),sub.events.map(len).sum(),(sub.delta>0).sum()])
            y=q[mask&q.bg.eq(bg)&q.method.eq('field')].set_index('j').sort_index()
            x=sub.set_index('j').sort_index()
            assert x.index.equals(y.index)
            for k in ['hit','road','goal']:
                pairs.append([name,bg,m,k,len(x),x[k].sum(),y[k].sum(),*dif(x[k].astype(bool),y[k].astype(bool))])
    totals=pd.DataFrame(rows,columns='stratum bg method n hit road goal comfort events_n scenes_reranked'.split())
    totals.to_csv(D/'strata_results.csv',index=False)
    pd.DataFrame(pairs,columns='stratum bg method outcome n before after avoided added pp low high p'.split()).to_csv(D/'strata_pairs.csv',index=False)
    return totals
if __name__=='__main__':
    if 'build' in sys.argv:print(build().direction.value_counts())
    if 'evaluate' in sys.argv:print(summarize().query("bg=='idm' and method=='field'"))
