"""Fail publication on a broken reference, font, split or paired study count."""
from pathlib import Path
import re,zipfile
import pymupdf as pdf
from docx import Document
from docx.oxml.ns import qn
import pandas as pd
import numpy as np
base=Path(__file__).parent
study=base/'study'

def check_links(path):
    with pdf.open(path) as d:
        main,refs=path.with_suffix('.md').read_text().split('## 参考文献')
        last=main.count('<!--page-->')
        ns=[int(i) for x in re.findall(r'\[(\d+(?:,\d+)*)\]',main) for i in x.split(',')]
        assert sorted(set(ns))==list(range(1,len(set(ns))+1))
        assert len(set(ns))==len(re.findall(r'^\[\d+\]',refs,re.M))
        assert 10<=last<=15
        assert len(d)==last+1
        y={i:d[last].search_for(f'[{i}]')[0].y0 for i in range(1,len(set(ns))+1)}
        seen=[]
        for p in list(d)[:last]:
            assert not any(x in p.get_text() for x in ('¿','�','RAcite','RAbib','#REF!'))
            for v in p.get_links():
                if v['kind']!=pdf.LINK_GOTO: continue
                key=int(re.search(r'\d+',p.get_textbox(v['from']+(-.4,-.1,.4,.1)))[0])
                assert v['page']==last and abs(y[key]-v['to'].y)<3 and min(y,key=lambda j:abs(y[j]-v['to'].y))==key
                seen.append(key)
                # The number itself has to be raised, not only its brackets.
                r=v['from']
                runs=[s for b in p.get_text('dict',flags=0)['blocks'] for l in b['lines']
                        for s in l['spans'] if pdf.Rect(s['bbox']).intersects(r) and str(key) in s['text']]
                assert any(s['size']<=7.5 for s in runs), (key,runs)
        assert sorted(seen)==sorted(ns)
        return len(seen)

def paper(stem,preview=None):
    path=base/(stem+'.md')
    md=path.read_text()
    main,refs=md.split('## 参考文献')
    n=main.count('<!--page-->')
    assert n==dict(integrated=15,compact=10,pairf=10,original=11)[stem]
    keys=[int(i) for x in re.findall(r'\[(\d+(?:,\d+)*)\]',main) for i in x.split(',')]
    count=check_links(path.with_suffix('.pdf'))
    word=Document(path.with_suffix('.docx'))
    assert len(word.tables)==main.count('**表 ')
    boxes=word._element.xpath('//w:fldSimple')
    numbers=[]
    for item in boxes:
        s=item.get(qn('w:instr'))
        k=int(re.search(r'REF Bib(\d+) ',s)[1])
        assert r'\h' in s
        assert item.find('.//'+qn('w:vertAlign')).get(qn('w:val'))=='superscript'
        assert item.find('.//'+qn('w:t')).text==str(k)
        numbers.append(k)
    assert numbers==keys and count==len(numbers)
    bookmarks=[s.get(qn('w:name')) for s in word._element.xpath('//w:bookmarkStart')]
    assert all(bookmarks.count(f'Bib{k}')==1 for k in keys)
    art=re.findall(r'\]\((figures/[^)]+)\.png\)',md)
    assert len(art)==len(word.inline_shapes)
    for k,pattern in [('图',r'!\[.*?\]\(figures/[^)]*\)'),('表',r'\*\*表 \d+.*?\*\*')]:
        for i,o in enumerate(re.finditer(pattern,main),1):
            assert re.search(k+' '+str(i)+r'(?!\d)',main[o.end():]), (stem,k,i)
    assert not re.search(r'(SSB|SSF|SSL|SSN|黄实线|白点线|青虚线|物理文件 11|图 0|~in\d|@[0-9])',main)
    for name in art:
        for ext in ('svg','png'): assert (base/(name+'.'+ext)).is_file()
        f=base/(name+'.pdf')
        if f.exists():
            display=pdf.open(f)
        else:
            with zipfile.ZipFile(base/'figures/prints.zip') as packed:
                display=pdf.open(stream=packed.read(f.name),filetype='pdf')
        with display as p:
            faces=[u[3] for u in p[0].get_fonts()]
            assert faces and all('SimSun' in u for u in faces),(name,faces)
    for folder in ([base,preview] if preview else [base]):
        with pdf.open(folder/(stem+'.pdf')) as d:
            assert len(d)==n+1 and '参考文献' in d[n].get_text()
            for i,p in enumerate(d):
                t=p.get_text()
                assert len(t)>500 and not any(k in t for k in ('¿','�','RAcite','RAbib','#REF!','PAGINATE','Error: Reference')), (i,stem)
    return dict(body_pages=n,reference_pages=1,references=len(set(keys)),superscript_links=count,
                figures=len(art),tables=len(word.tables),han_characters=len(re.findall('[一-龥]',main)),figure_font='SimSun')
def data(version=13):
    def load(f):
        return pd.read_csv(study/f)
    import hashlib
    for log in ['freeze.sha256','protocol.sha256']:
        for item in (base/log).read_text().splitlines():
            sig,src=item.split(maxsplit=1)
            rel=src.split('/next/')[-1]
            path=base/('frozen/road_data.py' if rel=='road_data.py' else rel)
            assert hashlib.sha256(path.read_bytes()).hexdigest()==sig,rel
    views=load('verified_views.csv')
    assert len(views)==96 and views[['meter','pixel','rad','size']].max().max()<1e-9
    probes=load('probe_precision.csv')
    assert probes.n.sum()==276907 and probes.changes.sum()==214
    nums=load('sensitivity3.csv')
    assert nums.probes.sum()==58 and nums[['contacts','decisions','grades']].sum().sum()==0
    read=load('readcheck.csv')
    assert len(read)==62 and read.states.sum()==73202 and read.futures.sum()==4365300
    assert read.reclass.sum()==5978 and read.missing.sum()==2200
    assert read[['x','y','fx','fy']].max().max()==0
    a=load("actions3.csv.gz")
    assert len(a)==299960
    before=load('legacy3.csv.gz')
    pd.testing.assert_frame_equal(a[['ds','r','f','e','action','hit','new']],before[['ds','r','f','e','action','hit','new']],check_dtype=False)
    np.testing.assert_allclose(a.margin,before.margin,atol=1e-5)
    cmp=pd.concat([pd.read_csv(f) for f in (study/'v3').glob('*.cmp')])
    assert len(cmp)==16757 and cmp.low.sum()==cmp.high.sum()==0
    corr=pd.concat([pd.read_csv(f) for f in (study/'corrected').glob('*.audit')])
    assert len(corr)==3 and not corr.reclass.any()
    x=pd.read_csv(study/'decisions3.csv.gz',low_memory=False)
    orig=x[(x.model=='old')&~x.site]
    assert len(orig)==8954 and (orig.base!=orig.tier).sum()==22
    assert orig.loc[orig.base_new & ~orig.tier_new,['r','e','f']].sort_values('f').values.tolist()==[[21,556,21267],[21,556,21269]]
    old=load('totals3.csv.gz').query("model=='old' and not site").set_index('rule')
    assert old.loc[['hold','brake','base','hard','tier','quotahard'],['hit','new']].values.tolist()==[[209,0],[122,2],[113,9],[129,4],[113,7],[113,1]]
    z=x.query("model=='new'")
    assert len(z)==10088
    ext=load('replicate_all.csv.gz')
    tables=[z[~z.site],z[z.site],ext]
    for t,n,hit in zip(tables,[8954,1134,1153],[[209,124,104,111,107,103,104,107],[62,47,31,31,29,20,20,21],[89,60,48,52,48,36,36,38]]):
        assert len(t)==n
        for _,sub in t.groupby(['ds','r']):
            np.testing.assert_array_equal(np.sort(sub.jointpair),np.sort(sub.quotajointpair))
        assert [int(t[rule+'_hit'].sum()) for rule in ['hold','jointbrake','base','hard','pair0','jointnopair','jointpair','quotajointpair']]==hit
    assert [int(t.jointpair_new.sum()) for t in tables]==[0,0,1]
    assert z.groupby(['site','grade']).jointpair_hit.sum().tolist()==[11,0,0,93,7,3,1,9]
    acc=load("accuracy3.csv.gz").groupby(["site","model"])[["off0","off1"]].sum()
    assert acc.values.tolist()==[[402,73],[194,63],[984,79],[135,84],[122,90],[195,92]]
    from sklearn.metrics import average_precision_score as ap
    extra=pd.concat([pd.read_csv(f) for f in (study/'v3').glob('*.rep.gz')])
    texts=[(base/f'{name}.md').read_text() for name in ('integrated','compact')]
    for j,v in enumerate([a[~a.site],a[a.site],extra]):
        q=v.iloc[::20]
        assert len(q)==[13125,1873,1759][j] and q.hit.sum()==[621,96,139][j]
        for k in ['w','stable','glr','peak']:
            assert all(f'{ap(q.hit,q[k]):.4f}' in text for text in texts)
        keep=v[v.road & q.road.values.repeat(20) & v.action.ne(0)]
        missed=keep[(keep.h>.02)&(keep.g<=.02)]
        assert [len(missed),missed.new.sum()]==[[189,9],[2,0],[25,2]][j]
    fig1=a.query("ds=='rounD' and r==21 and f==21269 and e==556").sort_values('action')
    assert len(fig1)==20
    scores=(fig1.w.values+fig1.wp.values)*.5
    costs=(fig1.h.values+fig1.hp.values)*.5
    assert np.round(scores[[0,8,16,17]],3).tolist()==[.074,.051,.047,.958]
    assert np.round(costs[[16,17]],3).tolist()==[.001,.892]
    assert np.flatnonzero(fig1.road.values & (scores<=.05)).tolist()==[16]
    assert '0.958' in texts[0] and '0.047' in texts[0] and ('actions15.png' if version==15 else 'actions13.png') in texts[0]
    den=load('density.csv.gz')
    assert len(den)==712 and den.hit512.sum()==den.hit1024.sum()==den.jointpair_hit.sum()==49
    assert (den.a512!=den.jointpair).sum()==16 and (den.a1024!=den.jointpair).sum()==17
    from metrics3 import loop,paired
    closed=load('loop_summary.csv').query('rep==1').set_index('m')
    assert closed.loc[['full','nopair','brake','pair','legacy','hard'], 'hit'].tolist()==[354,354,458,420,393,493]
    sim=[loop(seed) for seed in (90451,90217)]
    for key,row in closed.iterrows():
        z0=pd.concat([c[key] for c in sim],ignore_index=True)
        z1=pd.concat([c['full'] for c in sim],ignore_index=True)
        assert z0[['case','kind']].equals(z1[['case','kind']])
        for k in ['ego','hit','bg','success']:assert z0[k].sum()==row[k]
        assert paired(z0.hit,z1.hit)[:2]==(row.gained,row.lost)
    more=load('attribution3.csv').set_index('reference')
    assert more.loc['brake',['lo','hi']].round(2).tolist()==[3.96,6.25]
    v=pd.concat([load(f'blind_control/{g}_512_18_{k}_pair.csv') for g in (90451,90217) for k in ('merge','cross')],ignore_index=True)
    w=pd.concat([x['full'] for x in sim],ignore_index=True)
    assert v[['case','kind']].equals(w[['case','kind']])
    assert v.hit.sum()==365 and paired(v.hit,w.hit)[:2]==(35,24)
    if version==15:
        assert all('effect15.png' in t and '新增邻车接触' in t and '仅查自车' in t and '522' in t and '二次让行' in t for t in texts)
    elif version==14:
        assert all('interval14.png' in t and '新增邻车接触' in t and '仅查自车' in t and '600' in t and '二次让行' in t for t in texts)
    else:assert all('forest13.png' in t and '随机间隙' in t and '受限重选' in t and '610' in t for t in texts)
    for r in load('robust3.csv').itertuples():
        part=pd.concat([load(f'robust{r.net}/{g}_512_{r.ticks}_{k}_{r.policy}.csv') for g in (90451,90217) for k in ('merge','cross')])
        assert len(part)==2048 and part.hit.sum()==r.hit
    ctl=load('standalone.csv').query("not site and bank=='multi'").set_index("rule")
    assert ctl.loc[['base','net','cap0.02','quota'],['hit','new']].values.tolist()==[[113,9],[123,4],[129,4],[113,1]]
    s=load('score6.csv').groupby('name')[['tpr','fpr','tdcr','ttw','cover','ap','auc']].mean()
    doc=(base/'original.md').read_text()
    for k in ('TTC','RSS','GSSM','EA','v1','raw','gated'):
        assert '|'.join(f'{v:.3f}' for v in s.loc[k]) in doc,k
    f=pd.concat([pd.read_csv(p) for p in (study/'fullsix').glob('*.pred')])
    assert len(f)==68418 and f.off0.sum()==13317 and f.off1.sum()==4553
    d=load('response.csv.gz')
    z=d.groupby(['delay','feedback','policy']).agg(hit=('hit','sum'),new=('new','sum'))
    for key,val in zip(['hold','brake','single','full','pair','tiered'],[(443,443,0,443,443,0),(281,279,0,346,345,1),(262,261,0,337,337,1),(265,263,3,340,340,4),(268,266,2,338,338,3),(270,268,2,339,339,3)]):
        got=[]
        for delay in (.7,1.1):
            got.extend([z.loc[(delay,False,key),'hit'],*z.loc[(delay,True,key)]])
        assert tuple(got)==val,(key,got)
    assert len(d)==768*8*4
    roll=load('replan.csv.gz')
    assert len(roll)==384*2*6
    assert roll.query("stage=='update'").groupby('policy').hit.sum().to_dict()==dict(brake=95,single=92,full=93,guard=94,tiered=94,hold=210)
    assert roll.query("stage=='once' and policy=='full'").hit.sum()==132
    return dict(legacy_observations=20804,main_complete=13125,held_complete=1873,extra_complete=1759,main_road=8954,held_road=1134,extra_road=1153,verified_actions=335140,closed_loop_validation=2048,checked_source_positions=len(views),road_input_ablation=365)
if __name__=='__main__':
    import json,sys
    preview=Path(sys.argv[1]) if len(sys.argv)>1 else None
    result={k:paper(k,preview) for k in ('integrated','compact')}
    result.update(study=data(),word_preview_checked=bool(preview))
    print(json.dumps(result,ensure_ascii=False,indent=2))
