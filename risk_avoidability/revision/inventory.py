"""Content index for source/notes and extracted office/PDF text. Run from risk_avoidability."""
import ast, hashlib, re, zipfile, csv, os
from xml.etree import ElementTree as ET
from pathlib import Path
import pymupdf
p=Path('..')
roots=['dggt','studio','studio_patch','datasets','docs','tests','utils','carla_bridge','tools','text2entity','risk_avoidability','paper_artifacts']
paths=[x for x in p.iterdir() if x.is_file()]
for top in roots:
    for base,dirs,files in os.walk(p/top):
        dirs[:]=[s for s in dirs if s not in ('__pycache__','vendor','node_modules','highD_inD_exiD_rounD','_figures_备份_宋体前','revision') and not (s in ('figs','figures','pdf','paper_assets') and 'risk_avoidability' in base)]
        paths.extend(Path(base)/s for s in files)
paths += list((p/'risk_avoidability'/'paper_assets').glob('*.py'))+list((p/'risk_avoidability'/'paper_assets').rglob('*.md'))
rows=[]
for f in sorted(set(paths)):
    if f.suffix not in '.md .txt .sh .py .js .html .css .tex .pptx .docx .pdf .yaml .yml .cu .cpp .h .tsv'.split() or f.is_symlink():continue
    if f.suffix=='.pdf' and not ('reference paper' in str(f) or '期刊' in str(f) or '长尾场景' in str(f)):continue
    b=f.read_bytes()
    text=b.decode('utf8','replace')
    desc=''
    if f.suffix in ('.docx','.pptx'):
        with zipfile.ZipFile(f) as z:
            text='\n'.join(''.join(n.text or '' for n in ET.fromstring(z.read(k)).iter() if n.tag.endswith('}t')) for k in z.namelist() if re.match(r'(word/document|ppt/(slides/slide|notesSlides/notesSlide)\d+)\.xml',k))
    if f.suffix=='.pdf':
        with pymupdf.open(f) as doc:text='\n'.join(page.get_text() for page in doc)
    if f.suffix=='.py':
        try:
            tree=ast.parse(text.lstrip('\ufeff'))
            desc=' '.join((ast.get_docstring(tree) or '').split())[:155]
            symbols=[f'{x.name}@{x.lineno}' for x in ast.walk(tree) if isinstance(x,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))]
        except SyntaxError as exc:
            desc=str(exc)
            symbols=[]
    else:
        desc=' '.join(text.split())[:155]
        symbols=re.findall(r'^#{1,3} (.+)$|function\s+(\w+)\(',text,re.M)
        symbols=[x or y for x,y in symbols]
    rows.append([str(f.relative_to(p)),hashlib.sha256(b).hexdigest(),len(text.splitlines()),desc,' | '.join(symbols)])
with open('revision/inventory.csv','w',encoding='utf-8-sig') as h:
    w=csv.writer(h);w.writerow(['file','sha256','lines','description','symbols_or_titles']);w.writerows(rows)
print(len(rows),sum(r[2] for r in rows))
