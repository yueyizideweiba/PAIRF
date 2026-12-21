"""Review maintained source trees and the writing/reproduction entry points."""
from pathlib import Path
import ast,csv,hashlib,os,tokenize
from collections import Counter

here=Path(__file__).resolve().parent
root=here.parents[2]
roots=['dggt','studio','studio_patch','datasets','docs','tests','utils','carla_bridge','tools','text2entity','risk_avoidability','paper_artifacts']
exts='.py .cu .cpp .c .cc .h .js .ts .tsx .html .css .sh .md .tex .typ .yml .yaml'.split()
def walk():
    yield from [p for p in root.iterdir() if p.is_file()]
    for top in roots:
        for path,dirs,names in os.walk(root/top):
            dirs[:]=[s for s in dirs if s not in ('node_modules','__pycache__','vendor','.git','highD_inD_exiD_rounD','.venv')]
            for n in names:yield Path(path)/n
with open(here/'study/source.csv','w',encoding='utf-8-sig') as f:
    rows=csv.writer(f)
    rows.writerow('path sha256 lines ast duplicate_top_level_names'.split())
    for p in sorted(set(walk())):
        if p.suffix not in exts or p.is_symlink():continue
        raw=p.read_bytes()
        check=dupes=''
        if p.suffix=='.py':
            try:
                mod=ast.parse(raw,filename=str(p))
                check='ok'
                names=Counter(node.name for node in mod.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)))
                dupes=' '.join(k for k,n in names.items() if n>1)
            except SyntaxError as err: check=str(err)
            if check!='ok' or dupes:print(p.relative_to(root),check,dupes)
        rows.writerow([p.relative_to(root),hashlib.sha256(raw).hexdigest(),len(raw.splitlines()),check,dupes])
