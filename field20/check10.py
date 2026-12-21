"""Check both manuscripts directly against step records, paired trajectories and maps.
Run at risk_avoidability root, optionally pass a directory of DOCX exported PDFs.
"""
import sys,hashlib,gzip,json,re
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import binomtest
from verify10 import base,study,paper,data
from formula5 import check
from audit10 import N
def dependencies():
    keys=[]
    for fname in ('public9','extended9','locked10','native10','reserve10','dense11','strict12'):
        for line in (base/(fname+'.sha256')).read_text().splitlines():
            h,f=line.split()
            if fname=='public9' and f=='policy9.py':f='policy9_initial.py'
            assert hashlib.sha256((base/f).read_bytes()).hexdigest()==h,(fname,f)
            keys.append(f)
    return len(keys)
def roads():
    lists=[]
    for k in (4,5,9):
        a=[x.split() for x in (base/f'input{k}.txt').read_text().splitlines()[:-1]]
        assert len({x[2] for x in a})==len(a)
        lists.append({int(i):s for i,name,s,h in a})
    assert not (set(lists[2].values()) & set(lists[0].values())|set(lists[2].values()) & set(lists[1].values()))
    with gzip.open(N/'trials.jsonl.gz','rt') as h:t=pd.DataFrame(json.loads(x) for x in h)
    s=pd.concat([pd.read_csv(N/('screen_%d.csv'%i)) for i in (672,888)])
    assert len(t)==2808 and set(t.j)==set(s[s.included].j) and len(s)==960
    assert (t.j.map(lists[2])==t.scenario).all() and (s.j.map(lists[2])==s.scenario).all()
    v=t.dropna(subset='hit')
    assert len(v)==2782 and v.j.nunique()==107 and not t.duplicated(['j','method','bg']).any()
    q=v[v.method=='protect']
    assert (q.checks==q.steps).all()
    c=pd.read_csv(N/'check_conflict.csv')
    assert set(c.j)==set(v.j) and (c.start>0).all()
    pairs=pd.read_csv(N/'public_pairs.csv')
    a=pairs[(pairs.bg=='ppo')&(pairs.reference=='hybrid')]
    assert (a.base.sum(),a.final.sum())==(6,3)
    hard=v[v.j.isin(c.loc[c.cv_min<=0,'j'])]
    assert hard.j.nunique()==23
    hard.groupby(['bg','method'])[['hit','road','goal','delta','changed']].sum().astype(int).to_csv(N/'cv23.csv')
    return dict(screened=len(s),active=v.j.nunique(),distinct_from_prior=True,methods=v.method.nunique(),trials=len(v),checked_protect_steps=int(q.checks.sum()),potential_cv_intersections=hard.j.nunique(),fully_observed=int((c.covered==51).sum()),measured_overlaps_of_selected_pair_in_valid_frames=int((c.measured_min<=0).sum()))
def simulation():
    tabs=pd.read_csv(N/'summary.csv').set_index(['group','strategy'])
    lab=['primary','fresh','blind','mutual','novel_occluded','novel_aware','reserve_occluded','reserve_aware','dense_occluded','dense_aware']
    pub=pd.read_csv(N/'public.csv').set_index(['bg','method'])
    for stem in ['integrated','compact']:
        t=(base/(stem+'.md')).read_text()
        rows=re.findall(r'^\|[^|]+\|((?:[0-9]+\|){5,6})$',t.split('**表 6')[1].split('**表 7')[0],re.M)
        groups=[g for g in lab if stem=='integrated' or g not in ('reserve_occluded','dense_occluded')]
        assert len(rows)==len(groups)
        for row,g in zip(rows,groups):
            f=tabs.loc[(g,'protect')]
            values=[f.N,*[tabs.loc[(g,m),'any'] for m in ('solo','mean','protect')]]
            if stem=='integrated':values.append(f.ego)
            values.append(f.neighbors)
            assert [int(s) for s in row.split('|')[:-1]]==values,(stem,g,values)
        rows=[s for s in t.split('**表 7')[1].splitlines() if s.startswith('|') and ' / ' in s]
        methods='pdm ppo conditioned_normal smart hybrid graph solo mean protect'.split()
        assert len(rows)==len(methods)
        for row,method in zip(rows,methods):
            assert list(map(int,re.findall(r'\d+',row)))==[pub.loc[(b,method),k] for b in ('idm','ppo') for k in ('hit','road','goal')]
    bb=pd.read_csv(study/'transfer5.csv.gz').query("test=='all5'").set_index(['kind','case']).sort_index()
    def gather(m):
        return pd.concat([pd.read_csv(p) for p in N.glob(f'primary_*_*_*_{m}.csv')]).set_index(['kind','case']).sort_index()
    a,b=gather('solo'),gather('protect')
    assert bb.index.equals(a.index) and a.index.equals(b.index)
    mask=bb.hold.eq('free')
    x,y=a.bg[mask],b.bg[mask]
    assert [x.sum(),y.sum(),(x&~y).sum(),(~x&y).sum()]==[12,9,4,1]
    assert [(a.hit&~b.hit).sum(),(~a.hit&b.hit).sum()]==[39,1]
    assert tabs.loc[('primary','independent'),'any']==635
    assert tabs.loc[('primary','strict'),'any']==626
    assert tabs.loc[('mutual','strict'),['switch','ego','neighbors']].tolist()==[772,478,217]
    assert all(len(list(N.glob(f'*_*_*_*_{k}.csv')))==20 for k in ('protect','strict','mean','solo'))
    return dict(primary=5120,avoided=39,added=1,previously_clear=len(x),new_neighbor_contacts=[12,9],p=float(binomtest(4,5).pvalue),table6_and_7_checked=True)
def shadow():
    parts=[]
    for f in sorted((N/'shadow').glob('*.csv.gz')):
        b=pd.read_csv(f)
        y=pd.read_csv(f.parent.parent/f.name[:-3])
        a=pd.read_csv(f.parent.parent/f.name[:-3].replace('protect','mean'))
        assert (b.P_full<=b.P_ablate+1e-10).all()
        np.testing.assert_array_equal(b.groupby('case').full.sum(),y.changed)
        assert set(y[y.hit!=a.hit].case).issubset(b[b['switch']>0].case)
        if f.name.startswith('primary_'):parts.append(b)
    d=pd.concat(parts)
    assert (len(d),d['switch'].sum(),(d.P_ablate>0).sum())==(53109,22,186)
    for name,at,who in [('aware_1671',93,0),('resume_253',109,1)]:
        tr=np.load(N/f'trace_{name}.npz')
        assert tr['stop'][who]==at and tr['g'][who,at,5]<=0 and tr['g'][1-who].min()>0
        np.testing.assert_array_equal(tr['q'][0,0],tr['q'][1,0])
    for s in ['integrated','compact']:
        t=(base/(s+'.md')).read_text()
        assert '53 109' in t and '22 次' in t and '0.247' in t
    return dict(primary_decisions=53109,positive_under_ablation=186,changed_decisions=22,positive_case=1671,negative_case=253)
def views():
    s=np.load(N/'trace_cross_413.npz')
    assert s['g'][:,:125,:].min()>0 and s['g'][1,125,5]<0 and s['g'][::2].min()>0
    assert abs(s['g'][2,:,5].min()-12.55)<.005
    assert abs(s['q'][2,125,0,0]-26.83)<.005
    a,b=[np.load(N/f'trace_{k}_61.npz') for k in ['occluded','aware']]
    np.testing.assert_array_equal(a['solo'][:,2],b['solo'][:,2])
    np.testing.assert_array_equal(a['q'][1,:122,0],b['q'][1,:122,0])
    assert a['stop'][1]==121 and a['g'][1,121,5]<=0 and abs(b['g'][1,121,5]-4.77)<.005
    scores=[]
    for k in (0,17):
        f=np.load(N/f'field_556_{k}.npz')
        h=f['heat']
        assert h.shape==(75,193,193) and np.isfinite(h).all() and h.min()>=0 and h.max()<=1.00001
        scores.append(f['scores'][:2].astype(float).round(3).tolist())
    assert scores==[[.151,.277],[.208,.247]]
    return dict(exposure_557_555=scores,scenario61_same_ego_through_s=4.84,scenario413_clearance_m=12.55)
if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else None
    d={'files_verified':dependencies(),'road':roads(),'simulation':simulation(),'figures_check':views(),'same_observation':shadow()}
    for stem in ('integrated','compact'):
        d[stem]=paper(stem,folder)
        for p in ([base,folder] if folder else [base]):
            assert not list(check(p/(stem+'.pdf')))
    d.update(word_preview_checked=bool(folder),replay={k:v for k,v in data().items() if k not in ('road_input_ablation','closed_loop_validation')})
    print(json.dumps(d,ensure_ascii=False,indent=2))

