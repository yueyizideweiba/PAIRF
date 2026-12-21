"""Audit both editions and their data. Run at project root, optional argv = DOCX preview folder."""
from verify10 import base,study,paper,data
from formula5 import check
from analysis5 import sets,get,dif
import sys, json, hashlib
import pandas as pd
import numpy as np
from pathlib import Path

def locked():
    count=0
    for name in ['frozen5','phase6','extra5','public5','challenge5','run8','holdout8']:
        for k,v in json.loads((base/(name+'.lock')).read_text()).items():
            src={'map37.pt':study/'map37.pt','wide.pt':study/'network5/wide.pt'}.get(k,base/k)
            assert hashlib.sha256(src.read_bytes()).hexdigest()==v, (name,k)
            count+=1
    return count

def public():
    sets=[]
    for i in [4,5]:
        lines=(base/f'input{i}.txt').read_text().splitlines()[:-1]
        sets.append({int(a):c for a,b,c,d in map(str.split,lines)})
    ids=sets[1]
    assert len(sets[0])==352 and len(set(ids.values()))==320 and not set(ids.values()).intersection(sets[0].values())
    ans={}
    for bg,n,k in [('idm',320,304),('ppo',160,152)]:
        df=pd.DataFrame(json.loads((study/f'public5_{bg}.json').read_text()))
        tab=pd.read_csv(study/f'tally5_{bg}.csv').set_index('method')
        assert len(df)==n*8 and len(tab)==8 and (df.bg==bg).all()
        assert set(df.j)==set(range(352,352+n)) and (df.j.map(ids)==df.scenario).all()
        assert not df.duplicated(['j','method']).any() and set(df.method)==set(tab.index)
        df=df[df.hit!='-'].copy()
        assert len(df)==8*k and (df.groupby('j').ego.nunique()==1).all()
        assert (df.groupby('j').size()==8).all()
        for m,x in df.groupby('method'):
            assert tab.loc[m,'n']==len(x)==k
            for c in ['hit','road','goal']:
                assert tab.loc[m,c]==x[c].sum()
        a,b=[df[df.method==m].set_index('j') for m in ['node','graph']]
        for j in a.index:
            t=min(a.steps[j],b.steps[j])
            u,v=[{x for x,y in w.events[j].items() if y<=t} for w in (a,b)]
            assert u==v
        ans[bg]=dict(scenes=n,active=k,methods=8,eligible_rollouts=len(df),common_prefix_pair_changes=0)
    return ans

def sim():
    table=pd.read_csv(study/'aggregate5.csv').set_index(['test','method'])
    pair=pd.read_csv(study/'tests5.csv')
    out={}
    for test,expected in [('all5',[650,610]),('first',[260,266]),('second',[379,368])]:
        tag,kinds=sets[test]
        d={}
        for m in table.loc[test].index:
            x=pd.concat([get(tag,k,m) for k in kinds],ignore_index=True)
            d[m]=x
            assert np.array_equal(x.case,np.tile(np.arange(1024),len(kinds)))
            assert ((x.ego|x.bg)==x.hit).all() and not (x.ego & x.bg).any()
            for c in ['hit','ego','bg','success']:
                assert x[c].sum()==table.loc[(test,m),c]
        a,b=d['node'],d['guard']
        assert [a.hit.sum(),b.hit.sum()]==expected
        assert a[['case','kind']].equals(b[['case','kind']])
        for c in ['hit','ego','bg','success']:
            r=pair.query("test==@tag and a=='node' and b=='guard' and item==@c").iloc[0]
            np.testing.assert_allclose(dif(a[c],b[c]), r[['cleared','added','pp','lo','hi','p']].astype(float))
        out[tag]=dict(n=len(a),node_guard=expected,others=[int(a.bg.sum()),int(b.bg.sum())])
    return out

def counterfactual():
    d=pd.read_csv(study/'transfer5.csv.gz')
    assert len(d)==9216 and not d.duplicated(['test','kind','case']).any()
    a=pd.read_csv(study/'transfer5.csv').set_index(['test','hold'])
    for key,q in d.groupby(['test','hold']):
        x=q.node.eq('other');y=q.guard.eq('other')
        row=a.loc[key]
        assert (len(q),x.sum(),y.sum())==(row.n,row.node_others,row.guard_others)
        np.testing.assert_allclose(dif(x,y),row[['cleared','added','pp','lo','hi','p']])
    assert a.loc[('all5','free'),['n','node_others','guard_others','p']].tolist()==[1384,12,9,.375]
    v=np.load(study/'triple5_cross_413.npz')
    g=v['gaps']
    assert g[:,:-1].min()>0 and g[1,-1,5]<0 and g[::2].min()>0
    np.testing.assert_allclose(g[[0,2],-1,5],[2.3983,12.5460],atol=1e-4)
    np.testing.assert_allclose(v['states'][1,-1,2,0]-v['states'][0,-1,2,0],2.52,atol=.005)
    m=pd.read_csv(study/'measured5.csv')
    assert m.frame.to_list()==list(range(5150,5226)) and abs(m.measured_gap.min()-1.50770)<.00001
    for k in ['compact','integrated']:
        t=(base/(k+'.md')).read_text()
        assert all(x in t for x in ['1 384','12 减至 9','0.375','413','2.52 m'])
    return dict(matched=len(d),clean_baseline=1384,node_guard=[12,9],measured_frames=len(m))
def main():
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else None
    out=dict(locked_entries=locked(),public=public(),simulation=sim(),counterfactual=counterfactual())
    for stem in ('integrated','compact'):
        out[stem]=paper(stem,folder)
        for p in ([base,folder] if folder else [base]):
            assert not list(check(p/(stem+'.pdf')))
        assert '工况' not in (base/(stem+'.md')).read_text()
    out.update(word_preview_checked=bool(folder),replay=data())
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
