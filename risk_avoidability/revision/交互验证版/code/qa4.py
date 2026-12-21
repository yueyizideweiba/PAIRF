"""Check both papers, paired-control comparisons, simulator provenance and map panels."""
import json,hashlib,sys
from pathlib import Path
import pandas as pd
import numpy as np
from verify import base,study,paper,data
from scipy.stats import binomtest
def check():
    out={}
    for f in ('public4','stress4','confirm4','return4'):
        for k,v in json.loads((base/(f+'.lock')).read_text()).items():
            assert hashlib.sha256((base/k).read_bytes()).hexdigest()==v,k
    z=pd.concat([pd.read_csv(f) for f in sorted((study/'assist4').glob('966*.csv'))],ignore_index=True)
    assert len(z)==4096*6 and not z.duplicated(['case','kind','policy']).any()
    assert z.groupby(['policy','kind']).size().eq(1024).all()
    u=z.pivot(index=['kind','case'],columns='policy',values='hit')
    assert u.sum().to_dict()==dict(brake=1156,oldpair=894,nopair=746,pair=750,oldnopair=896,assist=751)
    c=pd.read_csv(study/'confirm_stats4.csv')
    for x in c.itertuples():
        v={'all':u,'new':u.loc[['cutbrake','abort']],'high':u.loc[u.index.get_level_values(1)%2==1]}[x.subset]
        a,b=v[x.ref],v[x.new]
        assert [len(v),a.sum(),b.sum(),(a&~b).sum(),(~a&b).sum()]==[x.n,x.a,x.b,x.gain,x.loss]
        assert np.isclose(x.p,binomtest(x.gain,x.gain+x.loss).pvalue,atol=0)
    assert z.groupby('policy')[['ego','bg','success']].sum().loc[['brake','pair']].values.tolist()==[[1112,44,2767],[670,80,3211]]
    out['primary_4096']=u.sum().to_dict()
    held=pd.read_csv(study/'return4.csv')
    assert len(held)==4096 and not held.duplicated(['case','policy']).any()
    assert held.groupby('policy')[['hit','ego','bg','success']].sum().loc[['brake','pair','nopair','oldpair']].values.tolist()==[[196,102,94,683],[206,79,127,714],[206,79,127,716],[208,83,125,756]]
    out['withheld_1024']=held.groupby('policy').hit.sum().to_dict()
    q=pd.read_csv(study/'all_puffer4.csv')
    assert len(q)==2496 and not q.duplicated(['j','method','bg']).any()
    scenes=[v.split()[2] for v in (base/'input4.txt').read_text().splitlines() if v.startswith(tuple(map(str,range(10)))) and v.split()[0]!='9987']
    assert len(scenes)==len(set(scenes))==352
    assert all(scenes[x.j]==x.scenario for x in q[q.n.notna()].itertuples())
    assert q[q.j>=32].groupby(['j','bg']).n.count().isin([0,4,6]).all()
    for bg,n,m,r in [('idm',310,6,104),('ppo',91,4,27)]:
        t=q[(q.j>=32)&q.n.notna()&(q.bg==bg)]
        assert len(t)==m*n and t.groupby('j').size().eq(m).all()
        assert t.groupby('j').ego.nunique().eq(1).all()
        a=t[t.method=='joint']
        assert a.pair.gt(0).sum()==r
        agg=t.groupby('method')[['hit','out','goal']].sum().astype(int)
        out[bg]=agg.to_dict('index')
        if bg=='idm':
            assert a.pair.sum()==296
            assert agg.loc[['idm','ppo','hybrid','pdm','field','joint']].values.tolist()==[[19,20,181],[5,0,298],[3,0,295],[10,6,216],[8,6,209],[8,6,209]]
        else:
            assert agg.loc[['hybrid','pdm','field','joint']].values.tolist()==[[0,0,91],[0,1,72],[0,1,71],[0,1,71]]
    d=pd.read_csv(study/'clear4.csv')
    assert len(d)==d.j.nunique()==310 and (d.step>=0).sum()==104 and (d.delta>.05).sum()==91
    a=pd.read_csv(study/'spatial4.csv')
    assert a[['valid','hits','miss','fp']].values.tolist()==[[571,389,57,55],[571,389,36,63],[177,109,14,26],[177,109,7,28]]
    for stem in ['integrated','compact']:
        text=(base/(stem+'.md')).read_text()
        assert all(k in text for k in ['1 112','206','0.237','1 024','196','0.454','750','8 / 6 / 209','7.99','4.17'])
    return out
if __name__=='__main__':
    word=Path(sys.argv[1]) if len(sys.argv)>1 else None
    report={k:paper(k,word) for k in ('integrated','compact')}
    report.update(word_preview_checked=bool(word),experiments=check(),prior=data())
    print(json.dumps(report,indent=2,ensure_ascii=False))
