"""Fail on incomplete trials, inconsistent book-keeping, changed primary policy or broken manuscript."""
from pathlib import Path
from xml.etree.ElementTree import parse
import numpy as np,pandas as pd,sys,json,hashlib,os,contextlib,io,subprocess,gzip
from source15 import check
from verify13 import paper,data
from formula5 import check as formulas
from choice15c import choose15,positive
from regret15 import limit
from ablate15 import save
from report15 import compute,C,D
from strata15 import summarize
from evaluate15f import public
from check13 import views
V=Path(__file__).parent
def invariants():
    rng=np.random.default_rng(370)
    n,m=512,20
    x=rng.random((n,m))**2; valid=rng.random((n,m))>.4;valid[:,0]=1
    mid=rng.random((n,m))<.25;mid[:,0]=1
    c=rng.random((n,m))*.008;c[:,0]=0
    w=rng.dirichlet(np.ones(8),n)
    e=rng.random((n,8,m,6))
    P=positive(e,e[:,:,:1],w,C)
    assert np.all(P[:,0]==0) and np.all((P>=0)&(P<=1))
    N=(e[:,:,:,3:].max(-1)*w[:,:,None]).sum(1)
    assert np.all(N-N[:,:1]<=P+1e-10)
    for z in range(45):
        delta=(e[z,:,:,3:]-e[z,:,:1,3:]).clip(min=0).max(-1)
        # Independent definition via the convex variational objective for tail means.
        vals=np.array([t+4*(w[z,:,None]*np.maximum(delta-t,0.)).sum(0) for t in delta])
        np.testing.assert_allclose(vals.min(0),P[z],atol=1e-12)
    i=np.arange(n);args=(x,valid,mid,c,np.zeros(n,int),N,P)
    a,r=choose15(*args,C);b,t=choose15(*args,C+'zero');k,q=limit(*args,C)
    assert np.array_equal(r,t) and np.array_equal(r,q)
    assert np.all(P[i,a]<=P[i,b]+1e-10)
    for h in [a,b,k]:
        assert valid[i,h].all()
        assert np.all(x[i,h]<=np.where(x[i,r]<=.05,.05,x[i,r]+.30)+1e-9)
        assert np.all(x[i,h]+N[i,h]<=x[i,r]+N[i,r]+1e-9)
        assert np.all(~(valid&mid&(x<=.05)).any(1)|mid[i,h])
    for k in ('fixedf','fixedr'):
        for line in (D/(k+'.sha256')).read_text().splitlines():
            sig,path=line.split()
            assert hashlib.sha256((V/path).read_bytes()).hexdigest()==sig,path
    return dict(decision_rows=n,independent_tail_checks=45*m,changed_ranking=int((a!=b).sum()),policy_files_locked=True)
def sim():
    with contextlib.redirect_stdout(io.StringIO()):s,e=compute()
    s=s.set_index(['group','policy'])
    assert s.loc['test',['n','clear']].values.tolist()==[[3072,1772]]*5
    assert s.loc['test',['hit','ego','bg','induced']].values.tolist()==[[1300,923,377,0],[833,459,374,113],[659,227,432,113],[522,271,251,72],[512,272,240,65]]
    primary=e.query("group=='test' and ref=='off' and metric in ('hit','induced')")
    assert (primary.p<.025).all() and primary[['avoided','added']].values.tolist()==[[12,2],[7,0]]
    for k,v in [('prior',[95,92,18,16]),('base',[567,574,9,9]),('center',[204,205,16,15]),('mutual',[190,190,7,6]),('stress',[512,496,87,73])]:
        assert s.loc[k].loc[['off','full'],['hit','induced']].values.T.ravel().tolist()==v
    t=save()
    assert t.query("group=='balance'").hit.to_list()==[174,178,177,245,240,244]
    for tag in ['hold','off','full']:
        z=np.load(D/f'real_229_{tag}.npz')
        assert z['g'][:112].min()>0 and (z['g'][112,5]<=0)==(tag=='off')
        if tag=='full': assert abs(z['g'][:,5].min()-1.18)<.005
        if tag=='off': assert np.isclose(z['actions'][0,8],.2548,atol=.00006)
    return dict(test_n=3072,primary=primary.to_dict('records'),mixed=3072,stress_geometry=3072,base=5120,timing=1536,prior=768)
def benchmark():
    with contextlib.redirect_stdout(io.StringIO()):public(False)
    strata=summarize()
    a=pd.read_csv(D/'public.csv').set_index(['bg','method'])
    assert len(a)==26 and a.n.eq(284).all()
    assert (a.xs('field',level=1).Q>0).all()
    p=pd.read_csv(D/'screen_2592.csv')
    assert len(p)==2560 and p.included.sum()==290
    assert (D/'screen_2592.csv').read_bytes()==(V/'study/nine/screen_2592.csv').read_bytes()
    methods='pdm ppo conditioned_caut conditioned_normal conditioned_aggr smart hybrid solo14 noq3 single3 wide field'.split()
    for stem in ('integrated','compact'):
        text=(V/(stem+'.md')).read_text()
        lines=[r for r in text.split('**表 5')[1].splitlines() if r.startswith('|')][2:]
        assert len(lines)==len(methods)
        for line,m in zip(lines,methods):
            assert list(map(int,line.split('|')[2:-1]))==[a.loc[(b,m),k] for b in ['idm','ppo'] for k in ('hit','road','goal')]
        assert '待核' not in text and '留出地点' not in text and '工况' not in text
        assert all(t in text for t in ['PAIRF','522','512','0.0129','0.0156','新增邻车接触','表 5'])
    v=a.xs('field',level=1)
    agree=pd.read_csv(D/'command_agreement.csv').method.value_counts()
    assert agree['wide']==567 and agree['solo14']==488
    assert v.used.sum()==15568 and v.delta.sum()==179
    assert strata.query("bg=='idm' and stratum=='crossing' and method=='field'").n.item()==33
    pairs=pd.read_csv(D/'public_pairs.csv')
    assert pairs.query("method=='wide'")[['removed','added','avoided','induced','lost','gained']].sum().sum()==0
    assert pairs.query("method=='hybrid'").groupby('bg')[['removed','added','lost','gained']].sum().values.tolist()==[[0,0,14,2],[3,2,14,2]]
    return dict(no_P_equal=567,public_selected=290,public_active=284,backgrounds=2,public_configurations=7,shadow_equals_hybrid=568,steps=int(v.steps.sum()),ranked=int(v.used.sum()),overrides=int(v.delta.sum()))
if __name__=='__main__':
    preview=Path(sys.argv[1]) if len(sys.argv)>1 else None
    report={k:paper(k,preview) for k in ('integrated','compact')}
    for v in [V]+([preview] if preview else []):
        for name in ['integrated','compact']:assert not list(formulas(v/(name+'.pdf')))
    cells=parse(V/'figures/framework15.drawio').findall('.//mxCell')
    assert len(cells)==len(set(x.attrib['id'] for x in cells))>180
    report.update(docx_preview=bool(preview),diagram_nodes=len(cells),validation=invariants(),inputs=check(os.environ.get('VERIFY_RAW')=='1'),runs=sim(),public=benchmark(),observations=data(15),views=views())
    print(json.dumps(report,indent=2,ensure_ascii=False))
