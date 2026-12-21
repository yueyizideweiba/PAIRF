"""Local artifact audit. Run in the delivered directory, not in the source project root."""
from pathlib import Path
import json,hashlib,sys,re
import numpy as np,pandas as pd
from verify13 import paper
from formula5 import check
from source17 import check as source
import egomap18,safe17,guard17
V=Path(__file__).parent
D=V/'study/x17'
def validate():
    logs=['study/x17/'+x+'.sha256' for x in ['locked_sim','locked_public','losslock']]+['support17.sha256','lock18.sha256','guardstudy18.sha256','freeze19.sha256']
    counts=0
    for f in logs:
        for ln in (V/f).read_text().splitlines():
            h,k=ln.split()
            assert hashlib.sha256((V/k).read_bytes()).hexdigest()==h,k
            counts+=1
    result={'locked_files':counts,'source':source('--raw' in sys.argv)}
    rng=np.random.default_rng(5821)
    for b,c in [(2,2),(30,3),(16,3)]:
        n,m=256,20
        f=rng.random((n,m))
        e=rng.random((n,b,m,c+3)).clip(max=.94)/.94
        w=rng.dirichlet(np.ones(b),n)
        inputs=(f,np.ones_like(f,bool),rng.random((n,m))<.5,rng.random((n,m))*.008,np.zeros(n,int),e,e[:,:,:1],w,'res',c)
        inputs[2][:,0]=True
        inputs[3][:,0]=0
        k,r,N,P=guard17.rank(*inputs)
        from ego_priority import select
        assert np.array_equal(select(*inputs[:8],n_ego=c)[0],np.where(f[np.arange(n),r]>.05,r,k))
        for x,y in zip((k,r,N,P),safe17.rank(*inputs)):np.testing.assert_allclose(x,y)
        assert np.all(f[np.arange(n),k]<=f[np.arange(n),r])
        for i in range(n):
            assert not ((e[i,:,k[i],:c]>=1)&(e[i,:,r[i],:c]<1)).any()
            inc=np.maximum(0,e[i,:,k[i]]-e[i,:,0]).max(1)
            q=0;left=.25
            for j in np.argsort(-inc):
                v=min(left,w[i,j]);q+=inc[j]*v;left-=v
            assert abs(4*q-P[i,k[i]])<1e-10
    result['controlled_cases']=768
    a=pd.read_csv(D/'loss_results.csv')
    assert len(a)==30 and a.groupby('variant').seed.nunique().eq(3).all()
    for v,s in zip(a.variant,a.seed):
        assert (D/'paired'/f'{v}_{s}.pt').stat().st_size>100000
    assert pd.read_csv(D/'gradients.csv').shape[0]==3*32*2*5
    result['fits']=len(a)
    t=pd.read_csv(D/'locked_sweep.csv')
    assert not t[t.model=='locked'].raised.any()
    assert t.query("model=='locked' and budget==.05 and cost==.008").hits.tolist()==[103,20,36]
    q=pd.read_csv(D/'public18.csv')
    assert len(q)==674*6 and q.groupby(['j','bg']).method.nunique().eq(6).all()
    s=q.groupby(['method','bg'])[['hit','road','goal']].sum()
    for bg in ['idm','ppo','smart']: assert s.loc['aligned',bg].equals(s.loc['remove',bg])
    assert not q[q.method=='bypass'].diffvs_bypass.any()
    x,y,off,k,g=egomap18.data()
    assert not x[:26,[31,k],10].any() and not y[:26,[31,k],10].any()
    assert np.allclose(g[:,:26].min(1),[1.9248056,1.45987323],atol=1e-5)
    result['public']=dict(records=674,variants=6,figure_gap_m=g[:,:26].min(1).tolist(),P_changes=int(q[q.method=='aligned'].diffvs_remove.sum()))
    st=pd.read_csv(D/'summary19.csv')
    assert len(pd.read_csv(D/'public19.csv'))==1348
    a=st[st.scene=='all'].set_index(['set','model'])
    assert len(a)==15
    assert a.loc[('test17','res'),['hit','ego','new']].tolist()==[1535,731,182]
    assert a.loc[('extra18','res'),['hit','ego','new']].tolist()==[1352,516,121]
    result['samples']={k:int(a.loc[k,'res']['n']) for k in ['test17','extra18','proxy19']}
    alt=Path('/tmp/word14') if '--word-preview' in sys.argv else None
    for name in ('integrated','compact'):
        text=(V/(name+'.md')).read_text()
        for old in ['跨地点样本接触','跨地点样本','0.7158','工况','—|—|—','1.91 m','public17.png']:assert old not in text,old
        assert '|完整重选|5|0|278|3|0|295|' in text
        for p in ([V,alt] if alt else [V]):assert not list(check(p/(name+'.pdf')))
        result[name]=paper(name,alt)
    return result
if __name__=='__main__':
    log=validate()
    print(json.dumps(log,indent=2))

