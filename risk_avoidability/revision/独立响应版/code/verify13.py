"""Fail publication on a broken reference, font, split or paired study count."""
from pathlib import Path
import re,zipfile
import pymupdf as pdf
from docx import Document
from docx.oxml.ns import qn
import pandas as pd
import numpy as np
base=Path(__file__).resolve().parent.parent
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
if __name__=='__main__':
    import sys
    for key in ('integrated','compact'):
        print(key,paper(key,Path(sys.argv[1]) if len(sys.argv)>1 else None))
