"""Run from project root. Optional preview folder contains PDFs exported from Word files."""
import sys, json, io, os, contextlib, gzip
from pathlib import Path
import numpy as np, pandas as pd
from xml.etree.ElementTree import parse
from verify13 import base,study,paper,data
from check13 import views
from source14 import check
from formula5 import check as formulas
from evaluate14 import sim, public, D
from pairs14 import calc
def invariants():
    from choice14r import select
    from choice14 import select as synth
    rng=np.random.default_rng(127)
    n=512;m=20;idx=np.arange(n)
    x=rng.random((n,m))**2;v=rng.random((n,m))>.33;v[:,0]=1
    y=rng.random((n,m))<.3;y[:,0]=1
    cost=rng.random((n,m))*.01;cost[:,0]=0
    h=rng.random((n,6,m,6));h[h>.8]=1
    prob=rng.dirichlet(np.ones(6),n)
    for method in ['tier','nop','solo14','resid','rbase','guard14']:
        args=(x,v,y,cost,np.zeros(n,int),h,prob,method)
        act,r,N,P,_=select(*args)
        if method in ('tier','nop','solo14','rbase'):
            for a,b in zip(synth(*args),select(*args)):np.testing.assert_allclose(a,b)
        assert v[idx,act].all() and np.all(x[idx,act]<=x[idx,r]+.02+1e-9)
        assert ((x[idx,r]>.05)|(x[idx,act]<=.05)).all()
        gentle=(v&y&(x<=.05)).any(1)
        assert np.all(~gentle|y[idx,act])
        total=x+cost+N
        assert np.all(total[idx,act]<=total[idx,r]+1e-9)
        origin=r if method=='rbase' else np.zeros(n,int)
        if method!='resid':assert (N-N[idx,origin,None]<=P+1e-9).all()
    return dict(batch=n,variants=6)
def results():
    with contextlib.redirect_stdout(io.StringIO()):
        sim(); public(False);calc()
    latest=np.load(D/'trace_cross_413.npz')
    prior=np.load(study/'nine/trace_cross_413.npz')
    np.testing.assert_allclose(prior['q'],latest['q'][:3],rtol=0,atol=1e-10)
    np.testing.assert_array_equal(latest['tier'][:,2],latest['nop'][:,2])
    s=pd.read_csv(D/'sim.csv').set_index(['group','policy'])
    for name,ans in [('base',[648,610,598,600]),('new',[254,258,240,239]),('blind',[277,269,252,252]),('aware',[242,239,223,223]),('restart',[156,164,149,150])]:
        assert [s.loc[(name,k),'hit'] for k in ['solo14','protect','nop','tier']]==ans
    c=pd.read_csv(D/'common.csv').set_index(['group','metric'])
    assert c.loc[('base','bg'),['solo14','tier','avoided','induced']].tolist()==[81,61,23,3]
    z=pd.read_csv(D/'later.csv').set_index(['group','method'])
    assert z.loc[('base','solo14')].tolist()==[23,14,14,3,2,2]
    b=pd.read_csv(D/'pairs.csv')
    for m,numbers in [('solo14',[66,101,160]),('tier',[62,73,160]),('guard14',[62,73,160]),('stress14',[63,75,160])]:
        assert b.loc[(b.method==m)&b.group.str.startswith('locked'),'hit'].tolist()==numbers
    grid=pd.read_csv(D/'sweep.csv')
    assert len(grid)==2025 and grid.query("budget==.05 & cost==.008 & mix==.5 & cap==.02 & eta==1").hits.tolist()==[104,20,36]
    t=pd.read_csv(D/'public.csv').set_index(['bg','method'])
    p=pd.read_csv(D/'public_pairs.csv')
    assert p.query("method=='hybrid'")[['removed','added']].to_numpy().sum()==0
    assert t.n.eq(115).all()
    out=t.xs('tier',level=1)
    assert out['used'].sum()==6248 and out.delta.sum()==56 and out.checks.sum()==12956
    assert t.xs('nop',level=1).reused.sum()==230
    raw=pd.read_csv(study/'nine/screen_1632.csv')
    record={int(x[0]):x[2] for x in [l.split() for l in (base/'input14.txt').read_text().splitlines()[1:]]}
    assert len(raw)==960 and raw.included.sum()==116 and raw.j.map(record).eq(raw.scenario).all()
    for stem in ['integrated','compact']:
        text=(base/(stem+'.md')).read_text()
        lines=[r for r in text.split('**表 4')[1].splitlines() if r.startswith('|')][2:]
        methods='pdm ppo conditioned_normal smart hybrid solo14 single noq nop tier'.split()
        assert len(lines)==len(methods)
        for line,m in zip(lines,methods):
            assert list(map(int,line.split('|')[2:-1]))==[t.loc[(b,m),k] for b in ['idm','ppo'] for k in ('hit','road','goal')]
        assert 'Paired Action-Indexed' not in text and 'PAIRF' in text
    return dict(synthetic_primary=5120,unseen_timing=1536,response_twins=1024,second_yield=768,additional=2304,open_grid_rows=2025,public_selected=116,public_active=115,controls_reproduced=230,ego_steps=12956,pdm_steps=6248,reranked=56,no_P_same_plan=230)
if __name__=='__main__':
    preview=Path(sys.argv[1]) if len(sys.argv)>1 else None
    report={k:paper(k,preview) for k in ('integrated','compact')}
    for v in [base]+([preview] if preview else []):
        for name in ['integrated','compact']:assert not list(formulas(v/(name+'.pdf')))
    cells=parse(base/'figures/framework14.drawio').findall('.//mxCell')
    assert len(cells)==len(set(x.attrib['id'] for x in cells))>180
    report.update(docx_preview=bool(preview),diagram_nodes=len(cells),validation=invariants(),inputs=check(os.environ.get('VERIFY_RAW')=='1'),runs=results(),prior_observations=data(14),views=views())
    print(json.dumps(report,indent=2,ensure_ascii=False))

