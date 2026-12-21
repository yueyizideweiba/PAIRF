"""Fail publication on a broken reference, font, split or paired study count."""
from pathlib import Path
import re
import pymupdf as pdf
from docx import Document
from docx.oxml.ns import qn
import pandas as pd
import numpy as np
base=Path(__file__).parent
study=base/'study'

def check_links(path):
    with pdf.open(path) as d:
        last=15 if '15' in Path(path).stem else 10
        assert len(d)==last+1
        y={i:d[last].search_for(f'[{i}]')[0].y0 for i in range(1,30)}
        seen=[]
        for p in list(d)[:last]:
            assert not any(x in p.get_text() for x in ('¿','�','RAcite','RAbib','#REF!'))
            for v in p.get_links():
                if v['kind']!=pdf.LINK_GOTO: continue
                key=int(re.search(r'\d+',p.get_textbox(v['from']+(-.4,-.1,.4,.1)))[0])
                assert v['page']==last and abs(y[key]-v['to'].y)<2
                seen.append(key)
                # The number itself has to be raised, not only its brackets.
                r=v['from']
                runs=[s for b in p.get_text('dict',flags=0)['blocks'] for l in b['lines']
                        for s in l['spans'] if pdf.Rect(s['bbox']).intersects(r) and str(key) in s['text']]
                assert any(s['size']<=7.5 for s in runs), (key,runs)
        assert set(seen)==set(y) and len(seen)==34
        return len(seen)

def check_comparison():
    from sklearn.metrics import roc_auc_score, average_precision_score
    keys=['ds','r','e','f']
    d=pd.read_csv(study/'benchmark.csv.gz',float_precision='round_trip').set_index(keys)
    v=pd.read_csv(study/'spatial.csv').set_index(keys)
    a=pd.read_csv(study/'matched.csv.gz')
    t=pd.read_csv(study/'compared.csv').set_index(['method','metric'])
    z=pd.read_csv(study/'proxy.csv.gz',float_precision='round_trip').set_index(keys)
    assert len(d)==13125 and d.index.is_unique and d.label.sum()==672
    assert len(z)==20804 and z.index.is_unique
    assert len(v)==230 and v.index.is_unique and v.dropna().shape[0]==209
    assert v.index.isin(d.index).all() and v.free.sum()==328191 and v.positives.sum()==31408
    assert (v.groupby(level=[0,1]).size()==5).all() and (t.valid==5000).all()
    assert d.pairs.sum()==51100 and d.overflow.sum()==499 and (d.overflow>0).sum()==217
    assert abs(d.check0-d.conditional0).max()<1.e-9
    np.testing.assert_allclose(z.loc[d.index,'ours'],d.path0,atol=2e-6)
    truth=pd.read_csv(study/'dense.csv.gz').query('method=="keep"').set_index(keys).loc[d.index]
    np.testing.assert_array_equal(d.label,truth.either.astype(int))
    q=a.groupby('method')[['either','new_actor']].sum()
    freq=a.groupby(['method','ds','r','a']).size().unstack([1,2,3],fill_value=0)
    assert len(freq)==8 and freq.eq(freq.loc['guard']).values.all()
    assert q.loc['guard'].tolist()==[401,0] and not a.duplicated(keys+['method']).any()
    body=(base/'manuscript.md').read_text()
    for m,name in [('ru','Ru-Prob'),('conditional','GLR-C'),('centers','候选中心'),('peak','逐时峰值'),('path','PAIRF')]:
        s=d[m+'0']
        ap=average_precision_score(d.label,s)
        auc=roc_auc_score(d.label,s)
        gp,rec=v[[m+'_ap',m+'_recall']].groupby(level=[0,1]).mean().mean()
        np.testing.assert_allclose([ap,auc,gp,rec],[t.loc[(m,k),'value'] for k in ['ap','auc','grid_ap','grid_recall']])
        if m!='centers':
            assert f'|{name}|{ap:.3f}|{auc:.3f}|{gp:.3f}|{100*rec:.2f}|' in body
        assert q.loc[m].tolist()==dict(ru=[436,16],conditional=[396,19],centers=[395,15],peak=[387,16],path=[388,14])[m]
    time=pd.read_csv(study/'glr96.csv.gz').set_index(keys).loc[d.index]
    np.testing.assert_allclose(average_precision_score(d.label,time.glr96),.887220862,atol=1e-8)
    proxy=pd.read_csv(study/'proxy_stats.csv')
    assert (proxy.valid==5000).all() and z.label.sum()==2955
    for name,vals in z.groupby(level=0):
        assert len(vals.label.unique())==2
    for m in ['ru','conditional','ours','s_ttc_qtp','block']:
        ap=np.mean([average_precision_score(vals.label,vals[m]) for _,vals in z.groupby(level=0)])
        np.testing.assert_allclose(ap,proxy.set_index(['method','metric']).loc[(m,'ap'),'value'],atol=1e-7)
    assert len(pd.read_csv(study/'leave_one_recording.csv'))==46
    return dict(spatial_views=len(v),spatial_valid=len(v.dropna()),free_origins=int(v.free.sum()),
                spatial_positives=int(v.positives.sum()),proxy_instants=len(z),matched_actions=801)


def check_edition(stem,npage,nfig,ntab):
    body=(base/(stem+'.md')).read_text().split('## 参考文献')[0]
    assert 'PAIRF' in body and 'PAIR-Field' not in body
    assert '|PAIRF R+E+P|69|31|100|245|64|82|' in body
    assert len(body.split('<!--page-->'))==npage+1
    assert all(x not in body for x in ('补充材料','补图','待填','@CONT','@REFINE','整轨判交'))
    assert re.findall(r'\*\*表 (\d+)',body)==list(map(str,range(1,ntab+1)))
    urls=re.findall(r'!\[.*?\]\((.*?.png)\)',body)
    assert len(urls)==nfig and all((base/k).exists() for k in urls)
    doc=Document(base/(stem+'.docx'))
    assert len(doc.inline_shapes)==nfig and len(doc.tables)==ntab
    assert len(doc._element.xpath('//m:oMathPara'))==10
    x=doc._element
    refs=[a for a in x.xpath('//w:fldSimple') if a.get(qn('w:instr')).strip().startswith('REF ')]
    marked={b.get(qn('w:name')) for b in x.xpath('//w:bookmarkStart')}
    assert len(refs)==34 and len(marked)==29
    for fld in refs:
        assert fld.get(qn('w:instr')).split()[1] in marked
        assert fld.xpath('.//w:vertAlign',namespaces={'w':qn('w:r')[1:].split('}')[0]})[0].get(qn('w:val'))=='superscript'
    assert check_links(base/(stem+'.pdf'))==34
    return dict(pages=npage+1,body=npage,figures=nfig,tables=ntab,han=len(re.findall('[一-龥]',body)),
                links=len(refs),references=len(marked),equations=10)

def check_external():
    from sklearn.metrics import average_precision_score as AP,roc_auc_score
    keys=['ds','r','e','f']
    def read(f):
        return pd.read_csv(study/f,float_precision='round_trip')
    prior=read('site_audit.csv')
    pair=lambda a:set(zip(a.ds,a['loc']))
    a,b=pair(prior[prior.role!='holdout']),pair(prior[prior.role=='holdout'])
    assert len(b)==7 and not a&b and len(prior)==141
    h=read('heldout.csv')
    assert len(h)==1873 and h.label.sum()==96 and h.pairs.sum()==7104 and pair(h)==b
    assert (h.selected!=h.unguarded).sum()==3 and (h.selected>0).sum()==105
    assert h[['selected_hit','selected_new','unguarded_hit','unguarded_new']].sum().tolist()==[70,0,70,0]
    v=read('validation.csv').set_index(['split','metric','method'])
    assert (v.valid==5000).all()
    original=read('benchmark.csv.gz')
    learned=read('gssm.csv.gz')
    extra=read('forecast_bridge.csv.gz')
    assert len(learned)==len(extra)==len(original)+len(h) and learned.n.sum()==58204
    for label,d in [('heldout',h),('original',original)]:
        x=learned[learned.split==label].merge(d,on=keys,validate='1:1').merge(extra[extra.split==label],on=keys,validate='1:1')
        assert len(x)==len(d) and (x.n==x.pairs).all()
        for key in ['path','ru','conditional',*learned.columns[-4:]]:
            s=x[key if key in x else key+'0']
            for m,fn in [('ap',AP),('auc',roc_auc_score)]:
                np.testing.assert_allclose(fn(x.label,s),v.loc[(label,m,key),'val'],atol=1e-7)
        assert round(AP(x.label,x.bridge),3)==(.152 if label=='heldout' else .111)
    data=read('spatial.csv')
    for m in ['drift','drift_fine','gssm_grid']:
        y=read(m+'.csv')
        t=data[keys].merge(y,on=keys,validate='1:1')
        assert len(t)==230 and len(t.dropna())==209
        for k in ['ap','recall']:
            col=k if m=='drift_fine' else m.split('_')[0]+'_'+k
            result=t.groupby(keys[:2])[col].mean().mean()
            if m=='drift_fine':
                assert round(result,4)==dict(ap=.6162,recall=.6058)[k]
            else:
                np.testing.assert_allclose(result,v.loc[('grid',k,m.split('_')[0]),'val'])
    w=read('proxy_gssm.csv.gz')
    assert len(w)==20804 and not w.duplicated(keys).any()
    assert round(np.mean([AP(g.label,g.GSSM) for _,g in w.groupby('ds')]),4)==.1846
    outcomes={}
    for variant,n,expected in [('feedback',576,[[480,0],[48,15],[48,16],[196,0],[196,0],[68,0]]),
                                ('continuous_feedback',512,[[452,0],[35,14],[35,15],[135,0],[141,0],[56,4]])]:
        t=read(variant+'.csv')
        cols=['case','delay','lag']
        assert not t.duplicated(cols+['policy']).any() and len(t)==6*n
        assert (t.groupby(cols).size()==6).all()
        assert (t.groupby('case')[['speed','front_gap','rear_gap','closing','rear_closing','pulse']].nunique()==1).all().all()
        assert (t.any_hit==(t.front|t.rear)).all() and (t['first'].notna()==t.any_hit).all()
        order=['keep','idm','discrete','unguarded','selected','hybrid']
        counts=t.groupby('policy')[['front','rear']].sum().loc[order]
        assert counts.values.tolist()==expected
        outcomes[variant]=counts.to_dict(orient='index')
    return dict(heldout_sites=len(b),heldout_windows=len(h),gssm_pairs=int(learned.n.sum()),**outcomes)

def check_pairf():
    import hashlib
    from control_report import table,keys
    for line in (study/'controller.sha256').read_text().splitlines():
        digest,name=line.split()
        assert hashlib.sha256((base.parents[1]/name).read_bytes()).hexdigest()==digest
    totals=pd.read_csv(study/'control_counts.csv').set_index(['split','policy'])
    paired=pd.read_csv(study/'control_paired.csv').set_index(['split','reference'])
    checks={}
    for split,n,contacts in [('grid',576,[49,1]),('continuous',512,[36,3]),('shift',1024,[18,3]),('coast',48,[0,0])]:
        d=table(split)
        assert (d.groupby('policy').size()==n).all()
        assert (d.any_hit==(d.front|d.rear)).all() and (d['first'].notna()==d.any_hit).all()
        assert (d.groupby('case')[['speed','closing','rear_closing','front_gap','rear_gap','pulse']].nunique()==1).all().all()
        out=d.groupby('policy')[['front','rear','any_hit','braked']].sum()
        assert out.loc['pairf',['front','rear']].tolist()==contacts
        pd.testing.assert_frame_equal(out,totals.loc[split,out.columns].sort_index(),check_dtype=False)
        for field in ['front','rear','any_hit']:
            v=d.pivot(index=keys,columns='policy',values=field)
            assert (v.pairf==v.physical).all()
        assert ((v.idm&~v.pairf).sum(),(v.pairf&~v.idm).sum())==tuple(paired.loc[(split,'idm'),['saved','added']])
        checks[split]=out.loc['pairf'].to_dict()
        if split=='shift':
            assert out.loc[['hybrid','idm','no_queue','no_rear'],'any_hit'].tolist()==[43,33,31,24]
            assert ((v.hybrid&~v.pairf).sum(),(v.pairf&~v.hybrid).sum())==(23,1)
            t=d.query("policy=='pairf'")
            assert [t.changes.sum(),t.commands.sum()]==[10819,25335]
            np.testing.assert_allclose(paired.loc[(split,'idm'),['delta_pp','lo','hi']].values,[-1.171875,-1.85546875,-.5859375])
        if split=='coast':assert out.at['pairf','braked']==0
    plates=pd.read_csv(study/'plate_audit.csv')
    for a in plates.itertuples():
        with np.load(base/'cache'/('plates_'+a.ds+'.npz')) as z:
            q=z['scores']
            usable=~z['mask']
            assert q.shape==(3,len(z['z']),len(z['x'])) and np.isfinite(q).all()
            assert z['mask'].sum()==a.overlap and usable.size==a.grid
            assert np.all((q[2]>=0)&(q[2]<=1))
            np.testing.assert_allclose(np.diff(z['x']),.25)
            np.testing.assert_allclose(np.diff(z['z']),.25)
            hist=np.bincount(2*z['truth'][usable].astype(int)+(q[2][usable]>=.5),minlength=4)
            assert hist.tolist()==[a.tn,a.fp,a.fn,a.tp]
    assert plates[['grid','overlap','fp','fn']].sum().tolist()==[156628,10926,569,350]
    return dict(controller=checks,diagnostic_grids=len(plates))

def check_interaction():
    import hashlib
    from interaction_stats import read
    from interaction_progress import combined
    from interaction_margin_stats import summary
    from sklearn.metrics import average_precision_score
    for manifest in ('interaction','stress','replication'):
        for line in (study/(manifest+'.sha256')).read_text().splitlines():
            digest,name=line.split()
            assert hashlib.sha256((base.parents[1]/name).read_bytes()).hexdigest()==digest
    diag=pd.read_csv(study/'exposure_space.csv')
    origins=pd.read_csv(study/'exposure_origin.csv.gz')
    assert len(diag)==230 and len(origins)==13125
    assert not origins.duplicated(['ds','r','e','f']).any()
    assert diag[['m','pos','hard_saturated','exposure_saturated']].sum().tolist()==[328191,31408,23692,0]
    agg=diag.groupby(['ds','r']).mean().mean()
    np.testing.assert_allclose([average_precision_score(origins.label,origins[x]) for x in ('hard','score')],[.911,.391],atol=.0005)
    np.testing.assert_allclose(agg[['hard_ap','exposure_ap','hard_mass','exposure_mass']],[.9781,.8270,.5698,.6881],atol=.00006)
    audit=pd.read_csv(study/'exposure_audit.csv')
    np.testing.assert_allclose(audit.R32,audit.Ag32+audit.delta32,atol=1.e-6)
    np.testing.assert_allclose(audit[['R32','Ag32']].values[:2],[[.959,.003],[.968,.955]],atol=.0005)
    with pdf.open(base/'figures/audit_exposure.pdf') as d:
        assert all('SimSun' in f[3] for f in d[0].get_fonts())
    scenes=pd.read_csv(study/'continuous_scenes.csv')
    np.testing.assert_allclose(audit[['R32','E32']],scenes[['hold32','E']],atol=1.e-6)
    for s in scenes.itertuples():
        with np.load(base/'cache'/f'continuous_{s.ds}.npz') as z:
            a=z['scores']
            assert a.shape==(4,len(z['z']),len(z['x'])) and np.isfinite(a).all()
            assert ((a[2:]>=0)&(a[2:]<=1)).all()
            np.testing.assert_allclose(np.diff(z['x']),.25)
            np.testing.assert_allclose(np.diff(z['z']),.25)
            np.testing.assert_allclose(a[2].max(),s.maxE,atol=1e-6)
    ts=pd.read_csv(study/'time_slices.csv')
    np.testing.assert_allclose(ts[['at_hold','at_brake']],[[.643,.001],[.668,.156],[.823,.114]],atol=.0005)
    progress=pd.read_csv(study/'interaction_progress.csv').set_index(['split','policy'])
    count=pd.read_csv(study/'interaction_counts.csv').set_index(['split','type','policy'])
    pair=pd.read_csv(study/'interaction_paired.csv').query("type=='both'").set_index(['split','reference'])
    near=pd.read_csv(study/'interaction_clearance.csv.gz')
    totals={}
    for split,n in [('test',384),('lag',192),('stress',192)]:
        raw=combined(split)
        for kind in ('merge','cross'):
            d,t=read(split,kind)
            assert len(d)==7*n//2
            for k,q in d.groupby('policy'):
                assert count.at[(split,kind,k),'contact']==q.contact.sum()
        for policy,g in raw.groupby('policy'):
            r=progress.loc[split,policy]
            assert [len(g),int(g.contact.sum())]==[n,r.contact]
            for k in (50,60,70,75,80,90):
                assert ((~g.contact)&(g.distance>=5*g.speed*k/100)).sum()==r[f'pass{k}']
        contacts=raw.pivot(index=['kind','case'],columns='policy',values='contact')
        for policy in ['gap','cvhard','cvfield','hard','soft','unpaired']:
            ref=contacts[policy]
            paired=pair.loc[split,policy]
            assert int((ref&~contacts.full).sum())==paired.saved
            assert int((~ref&contacts.full).sum())==paired.added
        m=near[near.split==split]
        assert len(m)==n*7 and (m.le500==(m.min_axis_m<=.5)).all()
        totals[split]=contacts.sum().to_dict()
    np.testing.assert_allclose(pair.loc[('test','hard'),['saved','added','exact_p']].to_numpy(float),[2,0,.5])
    assert near[near.split=='test'].groupby('policy').le500.sum().loc[['hard','full']].tolist()==[146,122]
    tab,stats=summary()
    assert tab.loc[['hard','unpaired','full','pad'],['near','contact']].values.tolist()==[[86,51],[59,48],[60,48],[58,54]]
    pd.testing.assert_frame_equal(tab,pd.read_csv(study/'margin_counts.csv',index_col=0))
    pd.testing.assert_frame_equal(stats,pd.read_csv(study/'margin_paired.csv'))
    c=combined("test")
    for stem in ('manuscript','manuscript15'):
        body=(base/(stem+'.md')).read_text()
        for k,label in [('gap','仅净距'),('light','偏向轻刹'),('strong','偏向重刹'),('cvhard','匀速预测 R'),('cvfield','匀速预测 R+E+P'),('hard','QTP R'),('soft','QTP E+P'),('unpaired','QTP R+E'),('full','PAIRF R+E+P')]:
            a=c[c.policy==k].groupby('kind').contact.sum()
            values=[a['merge'],a['cross'],totals['test'][k],progress.at[('test',k),'pass50'],totals['lag'][k],totals['stress'][k]]
            assert '|'+label+'|'+'|'.join(map(str,values))+'|' in body
    return dict(interactions=totals,margin_replication=tab.to_dict(orient='index'),exposure_valid=int(diag.m.sum()))


def check():
    short=check_edition('manuscript',10,9,4)
    long=check_edition('manuscript15',15,14,8)
    d=pd.read_csv(study/'delays.csv.gz')
    keys=['ds','r','e','f']
    assert not d.duplicated(keys+['n','rule']).any() and len(d)==78750
    x=d.pivot(index=keys,columns=['n','rule'],values='a')
    mismatched=x[2,'net']!=x[2,'event']
    assert mismatched.sum()==41 and (x[2,'net']!=x[21,'net']).sum()==3
    for n in [2,21]:
        q=d[d.n==n].groupby('rule')[['contact','new','full_contact','full_new']].sum()
        assert q.loc[['scene','net','event']].values.tolist()==[[381,33]*2,[401,0]*2,[426,0]*2]
    z=pd.read_csv(study/'accuracy.csv.gz').set_index(keys).loc[x.index]
    assert ((z.net!=z.event)==mismatched).all() and (z.net!=x[2,'net']).sum()==48
    assert z[['net_hit','event_hit','net_new','event_new']].sum().tolist()==[401,426,0,0]
    c=pd.read_csv(study/'cancellation.csv')
    assert len(c)==233 and len(c.drop_duplicates(keys))==99
    np.testing.assert_allclose(c.H-c.B,c.after-c.base,atol=5e-7)
    g=pd.read_csv(study/'road.csv.gz')
    assert not g.duplicated(['r','e','f','rule']).any()
    r=g[g.rule=='keep']
    assert len(r)==2439 and r.line.sum()==992 and r.arc.sum()==1918 and (r.line&r.arc).sum()==815
    assert g.groupby('rule')[['contact_l','new_l','contact_c','new_c']].sum().loc[['keep','line_scene','line_net','arc_scene','arc_net']].values.tolist()==[
        [457,0,295,0],[271,33,227,25],[289,0,228,0],[374,16,107,0],[375,6,156,0]]
    b=pd.read_csv(study/'recheck.csv')
    assert b.different_arrays.isna().all() and len(b)==79 and b.n.sum()==39438
    v=pd.read_csv(study/'readout.csv').query('ds=="All" and model=="full_37"')
    np.testing.assert_allclose(v[['map_ade','ade']].values,[[.309,.289],[.344,.324]],atol=.0005)
    assert v.changed.tolist()==[2421,2379]
    return dict(**check_interaction(),**check_pairf(),**check_comparison(),**check_external(),short=short,long=long,split_recordings=79,history_rechecked=39438,complete_replays=13125,
                map_replays=2439,delay_grid=21,guard_disagreements=41)

if __name__=='__main__':
    import sys
    print(check())
    for path in sys.argv[1:]:print(path,check_links(path))
