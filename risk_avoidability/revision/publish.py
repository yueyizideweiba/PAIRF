"""Render Markdown to Typst PDF with vector graphics and editable Word with Office math."""
import sys,os,re
from pathlib import Path
import typst,pypandoc,pymupdf
from docx import Document
from docx.shared import Pt,Mm
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
os.chdir(Path(__file__).resolve().parent)
style=r'''
#set page(paper:"a4",margin:(x:21mm,y:19mm),numbering:"1",
  header: context [#text(8.4pt,fill:rgb("#526862"))[交通安全与自动驾驶 #h(1fr) #running] #v(-4pt) #line(length:100%,stroke:.5pt+rgb("#C8D5D1"))])
#set text(font:("Libertinus Serif","SimSun","WenQuanYi Micro Hei"),size:10.45pt,lang:"zh",region:"CN",fill:rgb("#161B1B"))
#set par(justify:true,leading:.64em,spacing:.85em)
#set block(above:.7em,below:.7em)
#set heading(numbering:none)
#show heading: set text(font:("Libertinus Serif","Microsoft YaHei","WenQuanYi Micro Hei"),fill:rgb("#174D47"))
#show heading.where(level:1): it=>align(center,text(17pt,it.body))
#show heading.where(level:2): set text(size:13pt)
#show heading.where(level:3): set text(size:11.4pt)
#show strong: set text(font:("Libertinus Serif","Microsoft YaHei","WenQuanYi Micro Hei"))
#show link: set text(fill:rgb("#1F6F5F"))
#show figure.caption: set text(size:9.25pt)
#show figure.caption: set par(leading:.45em)
#set figure(gap:5pt)
#set image(width:100%)
#show table: set text(size:9.6pt)
#set table(inset:(x:4pt,y:4pt),stroke:none)
#show math.equation: set text(size:10.3pt)
'''
def build(name):
    text=Path(name+'.md').read_text()
    title=text.splitlines()[0][2:]
    typ='#let running = "'+title+'"\n'+style
    for part in text.split('<!--page-->'):
        src=pypandoc.convert_text(part.replace('.png)', '.svg)'), 'typst',format='markdown-auto_identifiers')
        def cols(m):
            n=int(m[1])
            return 'columns: ('+','.join(['1.92fr']+['1fr']*(n-1))+',),\n    table.hline(stroke:.85pt),'
        src=src.replace(' sect ',' ∩ ').replace(' diameter ',' ∅ ')
        src=re.sub('columns: (\\d+),',cols,src)
        src=src.replace('table.hline(),','table.hline(stroke:.5pt),').replace('  )]\n  , kind: table','    table.hline(stroke:.8pt),\n  )]\n  , kind: table')
        if name=='proposal':
            src='#set text(size:12pt)\n#set par(leading:1.1em,spacing:1.25em)\n#show math.equation: set text(size:11.5pt)\n'+src
        elif part.strip().startswith('## 参考文献'):
            src='#set text(size:10.8pt)\n#set par(leading:.95em,spacing:1.55em)\n'+src
        elif '4.3　场景' in part:
            src='#set text(size:11pt)\n#set par(leading:.64em,spacing:.85em)\n'+src
        else:
            src='#set text(size:11.5pt)\n#set par(leading:1em,spacing:1.15em)\n'+src
        typ+=src+'\n#pagebreak(weak:true)\n'
    t=Path(name+'.typ')
    t.write_text(typ)
    typst.compile(str(t),output=name+'.pdf',font_paths=['/usr/local/share/fonts','/usr/share/fonts'])
    with pymupdf.open(name+'.pdf') as d:
        for n,p in enumerate(d):
            z=[b for b in p.get_text('blocks') if b[1]>39 and b[3]<805]
            print(n+1,len(p.get_text()),round(max((b[3] for b in z),default=0)),str(z[0][4])[:16] if z else '')
            p.get_pixmap(matrix=pymupdf.Matrix(.9,.9)).save('/tmp/'+name+str(n+1)+'.png')
    md=re.sub(r'!\[(.*?)\]\((.*?.png)\)',lambda m:'!['+m[1]+']('+m[2]+'){width=16.75cm}',text)
    md=md.replace('<!--page-->','\n```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n')
    pypandoc.convert_text(md,'docx',format='markdown-auto_identifiers',outputfile=name+'.docx')
    d=Document(name+'.docx')
    for sec in d.sections:
        sec.page_width=Mm(210);sec.page_height=Mm(297)
        sec.left_margin=sec.right_margin=Mm(21);sec.top_margin=sec.bottom_margin=Mm(18)
    for st in d.styles:
        if st.type!=1:continue
        head=st.name.startswith('Heading')
        st.font.name='Times New Roman'
        st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'微软雅黑' if head else '宋体')
        st.font.size=Pt(16 if st.name=='Heading 1' else 12 if head else 9 if 'Caption' in st.name else 11.5 if name=='proposal' else 10.5)
        st.paragraph_format.space_before=Pt(4 if head else 0)
        st.paragraph_format.space_after=Pt(4)
        st.paragraph_format.line_spacing=1.1
    count=0
    for p in d.paragraphs:
        if p.style.name=='Heading 1':p.alignment=1
        if 'Caption' in p.style.name and p.text:
            count+=1
            p._p.insert(1,p.add_run('图 '+str(count)+'　')._r)
    for table in d.tables:
        for i,c in enumerate(table.columns):
            width=Mm(168*(1.92 if i==0 else 1)/(len(table.columns)+.92))
            c.width=width
            for cell in c.cells:
                cell.width=width
                for p in cell.paragraphs:
                    p.alignment=2 if i else 0
                    for r in p.runs:r.font.size=Pt(9)
    d.save(name+'.docx')
for name in sys.argv[1:] or ['manuscript']:build(name)
