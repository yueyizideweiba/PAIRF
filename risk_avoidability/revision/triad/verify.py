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
        assert 10<=last<=12
        assert len(d)==last+1
        y={i:d[last].search_for(f'[{i}]')[0].y0 for i in range(1,len(set(ns))+1)}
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
        assert sorted(seen)==sorted(ns)
        return len(seen)

def paper(stem,preview=None):
    path=base/(stem+'.md')
    md=path.read_text()
    main,refs=md.split('## 参考文献')
    n=main.count('<!--page-->')
    assert n==dict(integrated=12,pairf=12,original=11)[stem]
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
def data():
    load=lambda f:pd.read_csv(study/f)
    defs=load('policies.csv').query("domain=='road' and ds=='total'")
    baseline=defs[~defs.site].set_index('policy')
    assert baseline.after.tolist()==[126,178,115,111,120,125]
    assert baseline.new.tolist()==[0,4,0,6,3,3]
    assert (baseline[['safe','warn','critical','fail']].sum(axis=1)==8954).all()
    v=load('diagnosis.csv.gz').groupby('site')[['miss_brake','miss_single','miss_full','ref_hit','has_alt','missed_budget']].sum()
    assert v.values.tolist()==[[122,106,95,111,16,5],[42,13,9,40,31,31]]
    d=load('preference.csv.gz').query('stage in [1,2]').groupby(['site','policy'])[['hit','emergency']].sum()
    assert d.values.tolist()==[[1,38],[0,157],[3,38],[17,16],[5,58],[13,16]]
    d=load('integrated.csv.gz').groupby('site')[['hit_tier','new','edit']].sum()
    assert d.values.tolist()==[[112,4,23],[40,0,1]]
    assert load('gate_summary.csv').iloc[:,1:].sum().tolist()==[20377,4461,733,70,1,69]
    assert load('fresh.csv.gz').shape[0]==20804 and load('gate_check.csv.gz').shape[0]==1471
    s=load('warning.csv').query('mode=="held"').groupby('name')[['tpr','fpr','tdcr','ttw','cover','ap','auc']].mean()
    doc=(base/'original.md').read_text()
    for k in ('TTC','RSS','GSSM','EA','s_ttc_qtp','ours','v1','refresh'):
        assert '|'.join(f'{v:.3f}' for v in s.loc[k]) in doc,k
    ep=load('ap.csv').query("model=='EA'")
    assert ep.n.tolist()==[13125,1873] and ep['inf'].tolist()==[38,2]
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
    f=load('failures.csv')
    assert (f['class']=='truck').sum()==14
    online=load('online_check.csv')
    assert len(online)==62 and online.max_abs_error.max()<3e-8
    assert len(f)==17 and (f.time==3).sum()==11 and round(f.top_error.median(),3)==1.517
    return dict(main_complete=13125,held_complete=1873,main_road=8954,held_road=1133,observations=20804,interaction_initial_states=768,replan_initial_states=384)
if __name__=='__main__':
    import json,sys
    preview=Path(sys.argv[1]) if len(sys.argv)>1 else None
    result={k:paper(k,preview) for k in ('integrated','pairf','original')}
    result.update(study=data(),word_preview_checked=bool(preview))
    print(json.dumps(result,ensure_ascii=False,indent=2))
