"""Compile one source to a paginated PDF and an editable Word manuscript."""
import sys,os,re
from pathlib import Path
import typst,pypandoc,pymupdf
from docx import Document
from docx.shared import Pt,Mm,RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
os.chdir(Path(__file__).resolve().parent.parent)
style=r'''
#set page(paper:"a4",margin:(x:17mm,y:16mm),numbering:"1",
 header: context [#text(8.4pt,fill:rgb("#415463"))[#h(1fr) #running] #v(-5pt) #line(length:100%,stroke:.5pt+rgb("#A0ACB4"))])
#set text(font:("Libertinus Serif","SimSun"),size:10pt,lang:"zh",region:"CN",fill:rgb("#12191D"))
#set par(justify:true,leading:.60em,spacing:.72em)
#set block(above:.56em,below:.56em)
#set heading(numbering:none)
#show heading: set text(font:("Libertinus Serif","SimSun"),fill:rgb("#101D25"))
#show heading.where(level:1): it=>align(center,text(17pt,weight:"bold",it.body))
#show heading.where(level:2): set text(size:12.5pt)
#show heading.where(level:3): set text(size:11.2pt)
#show link: set text(fill:rgb("#175575"))
#show figure.caption: set text(size:9pt)
#show figure.caption: set par(leading:.4em)
#set figure(gap:4pt)
#set image(width:100%)
#show table: set text(size:9.2pt)
#set table(inset:(x:3pt,y:2.6pt),stroke:none)
#show math.equation: set text(size:10pt)
'''
# The square-bracket integers in prose are citation keys. Protect equations,
# figure links and confidence intervals from the Markdown parser.
citation=re.compile(r'\[(\d+(?:,\d+)*)\]')
def tokens(md):
    main,refs=md.split('## 参考文献')
    ids=[int(v) for v in re.findall(r'^\[(\d+)\]',refs,re.M)]
    seen=[]
    def marker(m):
        keys=m[1].split(',')
        for k in keys:
            if int(k) not in seen:seen.append(int(k))
        return 'RAcite'+'x'.join(keys)+'END'
    main=citation.sub(marker,main)
    if seen!=ids or ids!=list(range(1,len(ids)+1)):
        raise ValueError(f'Check citation order {seen}, bibliography {ids}')
    return main+'## 参考文献'+re.sub(r'^\[(\d+)\]',lambda m:'RAbib'+m[1]+'END',refs,flags=re.M)
ctag=re.compile(r'RAcite(\d+(?:x\d+)*)END')
btag=re.compile(r'RAbib(\d+)END')
def typst_links(s):
    def c(m):
        links=','.join('#link(<bib'+k+'>)['+k+']' for k in m[1].split('x'))
        return r'#box(baseline:-3.7pt)[#text(size:7.3pt)[\['+links+r'\]]]'
    s=ctag.sub(c,s)
    return btag.sub(lambda m:r'#box[\['+m[1]+r'\]]<bib'+m[1]+'>',s)

def word_links(p):
    from copy import deepcopy
    def element(tag,**kw):
        obj=OxmlElement('w:'+tag)
        for k,v in kw.items():obj.set(qn('w:'+k),str(v))
        return obj
    for r in list(p.runs):
        s=r.text
        if not ('RAcite' in s or 'RAbib' in s):continue
        def add(t,superior=False,field=None):
            run=p.add_run(t)
            if r._r.rPr is not None:run._r.insert(0,deepcopy(r._r.rPr))
            if superior:
                run.font.superscript=True
                run.font.color.rgb=RGBColor.from_string('173F5A')
            if field:
                fld=element('fldSimple',instr=' REF Bib'+field+r' \h \* MERGEFORMAT ')
                fld.append(run._r)
                r._r.addprevious(fld)
            else:r._r.addprevious(run._r)
        pos=0
        for m in re.finditer(r'RA(cite|bib)([\dx]+)END',s):
            if pos<m.start():add(s[pos:m.start()])
            if m[1]=='cite':
                add('[',True)
                for j,k in enumerate(m[2].split('x')):
                    if j:add(',',True)
                    add(k,True,k)
                add(']',True)
            else:
                add('[')
                key=m[2]
                r._r.addprevious(element('bookmarkStart',id=1000+int(key),name='Bib'+key))
                add(key)
                r._r.addprevious(element('bookmarkEnd',id=1000+int(key)))
                add(']')
            pos=m.end()
        if pos<len(s):add(s[pos:])
        r._r.getparent().remove(r._r)

def layout(path):
    with pymupdf.open(path) as d:
        for n,p in enumerate(d):
            z=[b for b in p.get_text('blocks') if b[1]>35 and b[3]<815]
            print(n+1,len(p.get_text()),round(max((b[3] for b in z),default=0)),str(z[0][4])[:15] if z else '')
spans={2:(2,3),4:(1,3),5:(1,2),6:(1,2),7:(1,2)}
widthsmm={2:[35,20,22,19,19,22,19,19],3:[53,40,41,41],4:[37]+[23]*6,5:[43]+[33]*4,6:[37]+[23]*6,7:[43]+[33]*4,8:[10,44,16,17,17,17,20,15,19],9:[35,18,20,20,18,24,17,23]}
def tabstyle(src,num):
    if num==1:return src
    ww=widthsmm[num];n=len(ww)
    def update(m):
        a,b=m.span()
        head=re.findall(r'\[([^\]]*)\]',m[1])
        assert len(head)==n,(num,head)
        vals=[' '.join(q.split()) for q in head]
        code='columns: ('+','.join(str(v)+'fr'for v in ww)+',),\n    align: ('+('center,left,'+'center,'*(n-2) if num==8 else 'left,'+'center,'*(n-1))+'),inset: (x:1.5pt,y:2.1pt),\n    table.hline(stroke:.85pt),\n    table.header('
        if num in spans:
            start,count=spans[num]
            code+=','.join('table.cell(rowspan:2,align:center+horizon)['+v+']'for v in vals[:start])+','
            for v in vals[start::count]:
                code+='table.cell(colspan:'+str(count)+')['+v.split(' ',1)[0]+'],'
            code+='table.hline(start:'+str(start)+',stroke:.35pt),'
            code+=','.join('['+v.split(' ',1)[1]+']'for v in vals[start:])+','
        else:
            code+=','.join('table.cell(align:center+horizon)['+v.replace('无接触 ','无接触 '+chr(92)+' ')+']' for v in vals)+','
        return code+'),'
    return re.sub(r'columns: .*?table.header\((.*?)\),',update,src,flags=re.S)
def wordtab(t,n):
    if n==1:return
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
    if n in spans:
        start,ct=spans[n]
        h=t.rows[0];v=[c.text for c in h.cells];second=t.add_row();h._tr.addnext(second._tr)
        for i,s in enumerate(v):
            if i<start:
                h.cells[i].merge(second.cells[i]).text=s
            else:
                group,label=s.split(' ',1)
                second.cells[i].text=label
                if (i-start)%ct==0:h.cells[i].merge(h.cells[i+ct-1]).text=group
    marg=OxmlElement('w:tblCellMar')
    for side in ['left','right']:
        v=OxmlElement('w:'+side);v.set(qn('w:w'),'36');v.set(qn('w:type'),'dxa');marg.append(v)
    t._tbl.tblPr.append(marg)
    for j,row in enumerate(t.rows):
        header=j==0 or (n in spans and j==1)
        for i,c in enumerate(row.cells):
            if j==0 and n in (8,9) and '无接触 'in c.text:c.text=c.text.replace('无接触 ','无接触\n')
            c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if header:
                pr=c._tc.get_or_add_tcPr()
                for old in pr.findall(qn('w:tcBorders')):pr.remove(old)
                line=OxmlElement('w:tcBorders')
                b=OxmlElement('w:bottom');b.set(qn('w:val'),'single');b.set(qn('w:sz'),'4');line.append(b);pr.append(line)
            for p in c.paragraphs:
                p.alignment=1 if header or i!=int(n==8) else 0
                p.paragraph_format.space_after=Pt(.55)
                p.paragraph_format.space_before=Pt(.55)
                p.paragraph_format.line_spacing=Pt(11)
                for r in p.runs:r.font.size=Pt(8.4 if n!=8 else 8.0)

def body(text):
    title=text.splitlines()[0][2:]
    typ='#let running = "'+title+'"\n'+style
    for page,part in enumerate(text.split('<!--page-->')):
        if page<len(slots)-1:
            chunks=part.strip().split('\n\n')
            part='\n\n'.join('RAindent'+c if c and not c.startswith(('#','![','|','$$','**表 ','**Action-','**关键词','**Keywords','注　')) else c for c in chunks)
        src=pypandoc.convert_text(part.replace('.png)', '.svg)').replace('spatial.svg','spatial.png').replace('directions.svg','directions.png').replace('responses.svg','responses.png'), 'typst',format='markdown-auto_identifiers')
        src=typst_links(src).replace("RAindent","#h(21pt,weak:false)")
        ids=iter(map(int,re.findall(r'\*\*表 (\d+)　',part)))
        src=re.sub(r'#table\(.*?table.header\(.*?\),',lambda m:tabstyle(m[0],origids[next(ids)-1]),src,flags=re.S)
        def cols(m):
            n=int(m[1])
            if n==8:return "columns: (2.05fr,.85fr,1.02fr,1.2fr,.85fr,1.02fr,.74fr,.85fr,),\n    table.hline(stroke:.85pt),"
            return 'columns: ('+','.join(['1.88fr']+['1fr']*(n-1))+',),\n    table.hline(stroke:.85pt),'
        src=src.replace(' sect ',' ∩ ').replace(' diameter ',' ∅ ')
        # Pandoc sometimes normalizes the seven columns to percentages.
        src=src.replace("columns: ("+", ".join(["14.29%"]*7)+"),", "columns: 7,")
        src=src.replace("columns: ("+", ".join(["12.5%"]*8)+"),","columns: (2.05fr,.85fr,1.02fr,1.2fr,.85fr,1.02fr,.74fr,.85fr,),\n    table.hline(stroke:.85pt),")
        src=re.sub('columns: (\\d+),',cols,src)
        src=src.replace('table.hline(),','table.hline(stroke:.5pt),').replace('  )]\n  , kind: table','    table.hline(stroke:.8pt),\n  )]\n  , kind: table')
        src=re.sub(r'#strong\[表 (.*?)\]',lambda m:'#align(center)[#text(size:9.3pt,weight:"bold")[表 '+m[1]+']]',src,flags=re.S)
        src=re.sub(r'(?m)^注　([\s\S]*?)\n\n',lambda m:'#block[ #set text(size:9.1pt); #set par(leading:.4em); 注　'+m[1]+']\n\n',src)
        if page==0:
            src=re.sub(r'#strong\[(?:Action-Conditioned|Avoidability|Paired|Tiered).*?]',lambda m:'#align(center)['+m[0]+']',src,flags=re.S)
        if part.strip().startswith('## 参考文献'):
            src='#set text(size:8.45pt)\n#set par(leading:.515em,spacing:.65em)\n'+src
        else:

            widths={'integrated':{2:100,3:100,4:99,5:91,11:61,12:75,14:77},'compact':{3:100,4:94,5:72,6:69,7:97,8:75,9:63,10:61}}
            width=widths.get(stem,{}).get(page+1,100)
            src=f'#set image(width:{width}%)\n'+src
            size,leading,spacing=10.5,(.79 if stem=="integrated" else .66),.94
            src=f'#set text(size:{size}pt)\n#set par(leading:{leading}em,spacing:{spacing}em)\n'+src
        src=re.sub(r'image\("figures/spatial.png"\)', 'image("figures/spatial.png",width:96%)',src)
        typ+=src+'\n#pagebreak(weak:true)\n'
    Path(stem+'.typ').write_text(typ)
    typst.compile(stem+'.typ',output=stem+'.pdf',font_paths=[str(Path.home()/'.fonts'),'/usr/share/fonts'])
    layout(stem+'.pdf')
def docx(text):

    # Keep exponents attached to one symbol in OMML when converting in LibreOffice.
    text=text.replace(r'0.02(a/6)^2',r'0.02a^2/36')
    # Rewrite delimiters that some Word-compatible readers misparse in OMML.
    text=text.replace(r'\rho_b(n)=(l_b|n^\top u_b|+w_b|n^\top v_b|)/2',
                      r'2\rho_b(n)=l_b\,\mathrm{abs}(n^T u_b)+w_b\,\mathrm{abs}(n^T v_b)')
    text=text.replace(r'|n^\top(X_{ik}(t)-x_e(t))|',r'\mathrm{abs}(n^T(X_{ik}(t)-x_e(t)))')
    text=text.replace(r'\hat a',r'a_s').replace(r'k^*',r'k^\star').replace(r'^\top',r'^T')
    text=text.replace(r'L_{ik}(t)^T',r'L_{ik}^T(t)')
    text=text.replace(r'R=1-\prod_i(1-r_i).',r'1-R=\prod_{i}{(1-r_i)}').replace(r'\mathbf{1}',r'\mathrm{ind}')
    text=text.replace(r'\tfrac12 t^2 B\left[a_s+b_k+c_{k0}+c_{k1}(t/T)+c_{k2}(t/T)^2\right]',
                      r'0.5t^2 B f_k,\quad f_k=a_s+b_k+c_{k0}+c_{k1}u+c_{k2}u^2,\quad u=t/T')
    text=text.replace('以实测位置 $y_j$ 到候选中心的标准化距离构造两种非一致性分数',
        r'令 $e_{kjb}$ 为实测位置 $y_j$ 与候选中心在第 $b$ 轴上的差除以对应尺度 $s_{kjb}$。以标准化距离构造两种非一致性分数')
    text=text.replace(r'd_{kj}=\left\|\operatorname{diag}(s_{kj})^{-1}(y_j-\mu_k(t_j))\right\|_2',
        r'd_{kj}^2=e_{kj1}^2+e_{kj2}^2')
    # Write an equivalent integral with named standardised limits.
    # Some legacy importers truncate a nested CDF in an OMML n-ary operand.
    text=text.replace('以纵向变量为条件，单步接触量为',r'令 $F(v,z)=\Phi((v-\rho z)/\sqrt{1-\rho^2})$。以纵向变量为条件，单步接触量为')
    text=text.replace(r'\int_{u_-}^{u_+}\phi(z)\left[\Phi\left(\frac{v_+-\rho z}{\sqrt{1-\rho^2}}\right)-\Phi\left(\frac{v_- -\rho z}{\sqrt{1-\rho^2}}\right)\right]\,dz',
                      r'\int_{u_-}^{u_+}{\phi(z)(F(v_+,z)-F(v_-,z))\,dz}')
    text=text.replace(r'\prod_m(1-\max_{j\in B_m}p_{ikj})',r'\prod_{m}{(1-\max_{j\in B_m}p_{ikj})}')
    text=text.replace(r'\prod_i(1-K_i(x,a))',r'\prod_{i}{(1-K_i(x,a))}')
    text=text.replace(r'\prod_i(1-r_i)',r'\prod_{i}{(1-r_i)}')
    text=text.replace('L(t)^T','L^T(t)')
    text=text.replace(r'L^T(t)',r'L^{T}(t)')
    for expr in [r'\cos\theta',r'\sin\theta',r'\theta',r'\rho','a_y','l',r'd\theta/ds',r'n^T u_b',r'n^T v_b',r'n^T(X_{ikm}(t)-x_e(t))',r'n^T(X-x_e)']:
        text=text.replace('|'+expr+'|',r'\mathrm{abs}('+expr+')')
    text=text.replace(r'标准化边界为 $u_\pm=(\pm d_1-m_1)/s_1$ 和 $v_\pm=(\pm d_2-m_2)/s_2$。令 $F(v,z)=\Phi((v-\rho z)/\sqrt{1-\rho^2})$。',
                      r'记 $c_1=-1,c_2=1$，$u_j=(c_j d_1-m_1)/s_1$，$v_j=(c_j d_2-m_2)/s_2$ 为上下界。令 $F(v,z)=\Phi((v-\rho z)/\sqrt{1-\rho^2})$，$f(z)=\phi(z)(F(v_2,z)-F(v_1,z))$。')
    text=text.replace(r'\int_{u_-}^{u_+}{\phi(z)(F(v_+,z)-F(v_-,z))\,dz}',r'\int_{u_1}^{u_2}{f(z)\,dz}')
    text=text.replace(r'\le(\mu g)^2',r'\le \mu^2 g^2')
    # LibreOffice cannot superscript a vector in brackets in the converted OMML.
    text=text.replace(r'\mu_k(t)=(vt,0)^T+\tfrac12t^2(a_s+b_k+c_{k0}+u c_{k1}+u^2 c_{k2})',r'\mu_k(t)=v_0 t+0.5t^2 f_k,\quad v_0=(v,0),\quad f_k=a_s+b_k+c_{k0}+u c_{k1}+u^2 c_{k2}')
    text=text.replace(r'0.008[(b/6)^2+\lambda(l)]',r'0.008[b^2/36+\lambda(l)]')
    # Avoid MS Office / MathML importers losing subscripts on square brackets.
    text=text.replace(r'[s_p(a)-s_p(h)]_+',r'\max(0,s_p(a)-s_p(h))')
    text=text.replace(r'[s-h]_+',r'\max(0,s-h)')
    text=text.replace(r'0.5[1-D(t)/1.5]_+',r'0.5\max(0,1-D(t)/1.5)')
    text=text.replace(r'a^*=',r'a^\star=')
    # Two successive display lines keep (11) within the Word text column.
    text=text.replace(r'-g\},\quad'+'\n'+r'P_L(a)=',r'-g\},'+'\n$$\n\n$$\n'+r'P_L(a)=')
    text=text.replace('$|A|',r'$\mathrm{abs}(A)')
    md=re.sub(r'!\[(.*?)\]\((.*?.png)\)',lambda m:'!['+m[1]+']('+m[2]+'){width=17.55cm}',text)
    md=md.replace('<!--page-->','\nPAGINATE\n')
    pypandoc.convert_text(md,'docx',format='markdown-auto_identifiers',outputfile=stem+'.docx')
    d=Document(stem+'.docx')
    for sec in d.sections:
        sec.page_width=Mm(210);sec.page_height=Mm(297)
        sec.left_margin=sec.right_margin=Mm(17);sec.top_margin=sec.bottom_margin=Mm(16)
        sec.header_distance=Mm(7);sec.footer_distance=Mm(7)
        p=sec.header.paragraphs[0];p.alignment=2
        p.add_run(text.splitlines()[0][2:]).font.size=Pt(8)
        p=sec.footer.paragraphs[0];p.alignment=1
        fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');p._p.append(fld)
    for st in d.styles:
        if st.type!=1:continue
        head=st.name.startswith('Heading')
        st.font.name='Times New Roman'
        st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体')
        st.font.color.rgb=RGBColor.from_string('131A1F')
        st.font.size=Pt(16 if st.name=='Heading 1' else 12 if head else 9 if 'Caption' in st.name else 10.5)
        st.paragraph_format.space_before=Pt(3 if head else 0)
        st.paragraph_format.space_after=Pt(4)
        st.paragraph_format.line_spacing=1.0
    for i,sh in enumerate(d.inline_shapes):
        widths={'integrated':[172,167,145,174,174,104,169,125,130,123,123],
                'compact':[175,160,109,109,110,110,169,114,111,101,97]}
        w=Mm(widths[stem][i] if stem in widths else 174)
        sh.height=int(sh.height*w/sh.width)
        sh.width=w
    count=page=0;new=False; discussion=False
    for p in list(d.paragraphs):
        if p.text.startswith("4　讨论与结论"):discussion=True
        if p.text=='PAGINATE':
            discussion=False
            p._p.getparent().remove(p._p);new=True;page+=1;continue
        if new:p.paragraph_format.page_break_before=True;new=False
        if p.style.name=='Heading 1' or p.text.startswith('Action-Conditioned'):p.alignment=1
        if 'Caption' in p.style.name and p.text:
            count+=1
            for r in p.runs:r.italic=False
            p._p.insert(1,p.add_run('图 '+str(count)+'　')._r)
            p.paragraph_format.line_spacing=Pt(11.5)
        elif 'Heading' not in p.style.name and not p._p.xpath('.//w:drawing') and not p._p.xpath('.//m:oMathPara'):
            isbody=slots[page]!=10 and not p.text.startswith(('关键词','Keywords','注　','Action-Conditioned')) and not re.match(r'^表 \d+　',p.text)
            p.paragraph_format.line_spacing=Pt(8.40 if slots[page]==10 else (14.15 if stem=='integrated' else 13.15))
            if p.text.startswith(('Action-Conditioned','Keywords')):
                for r in p.runs:r.font.size=Pt(10.0 if p.text.startswith('Action-Conditioned') else 9.4)
            if isbody:
                p.paragraph_format.first_line_indent=Pt(21)
                p.paragraph_format.space_after=Pt(2)
                ind=p._p.get_or_add_pPr().find(qn('w:ind'))
                ind.set(qn('w:firstLineChars'),'200')
            if slots[page]==10:
                p.paragraph_format.space_after=Pt(0.32)
                for r in p.runs:r.font.size=Pt(8.4)
            p.alignment=1 if re.match(r'^表 \d+　',p.text) or p.text.startswith(('Action-Conditioned','Avoidability','Paired','Tiered')) else 3
        if p._p.xpath('.//w:drawing'):
            p.alignment=1
            p.paragraph_format.space_after=Pt(2)
        if p._p.getprevious() is not None and p._p.getprevious().tag == qn('w:tbl'):
            p.paragraph_format.space_before=Pt(3)
        if p.text.startswith('注　'):
            p.paragraph_format.line_spacing=Pt(11.6)
            for r in p.runs:r.font.size=Pt(9)
        word_links(p)
    for nt,table in zip(origids,d.tables):
        table.autofit=False
        pr=table._tbl.tblPr
        borders=OxmlElement('w:tblBorders')
        for side in ['top','bottom','insideH','insideV','left','right']:
            b=OxmlElement('w:'+side);b.set(qn('w:val'),'single' if side in ['top','bottom'] else 'nil');b.set(qn('w:sz'),'7')
            borders.append(b)
        pr.append(borders)
        for i,c in enumerate(table.columns):
            width=Mm(175*(1.88 if i==0 else 1)/(len(table.columns)+.88))
            if nt in widthsmm:width=Mm(widthsmm[nt][i])
            c.width=width
            for j,cell in enumerate(c.cells):
                cell.width=width
                if not j:
                    line=OxmlElement('w:tcBorders')
                    b=OxmlElement('w:bottom');b.set(qn('w:val'),'single');b.set(qn('w:sz'),'4');line.append(b)
                    cell._tc.get_or_add_tcPr().append(line)
                for p in cell.paragraphs:
                    p.alignment=2 if i else 0
                    p.paragraph_format.space_after=Pt(1)
                    p.paragraph_format.space_before=Pt(1)
                    p.paragraph_format.line_spacing=Pt(11)
                    for r in p.runs:r.font.size=Pt(8.4)
        wordtab(table,nt)
    # Keep inline formulas at body size, including subscripts in fixed-height paragraphs.
    for r in d._element.xpath('//m:oMath//m:r'):
        pr=r.find(qn('w:rPr'))
        if pr is None:
            pr=OxmlElement('w:rPr')
            r.insert(1 if r.find(qn('m:rPr')) is not None else 0,pr)
        size=pr.find(qn('w:sz'))
        if size is None:
            size=OxmlElement('w:sz');pr.append(size)
        size.set(qn('w:val'),'18' if 'Lτ' in ''.join(r.xpath('ancestor::m:oMath//m:t/text()',namespaces={'m':qn('m:t')[1:-2]})) else '20')
    d.core_properties.author=os.environ.get('PAIRF_AUTHOR','')
    d.core_properties.title=text.splitlines()[0][2:]
    d.core_properties.last_modified_by=os.environ.get('PAIRF_AUTHOR','')
    d.save(stem+'.docx')
if __name__=='__main__':
    for stem in ["integrated","compact"]:
        if len(sys.argv)>1 and stem not in sys.argv and not sys.argv[1].startswith('--'):continue
        origids=[1,2,3,4,6,8]+([9] if stem=='integrated' else [])
        text=tokens(Path(stem+'.md').read_text())
        slots=[8]*text.count('<!--page-->')+[10]
        print(stem,flush=True)
        if '--word' not in sys.argv:body(text)
        if '--pdf' not in sys.argv:docx(text)
