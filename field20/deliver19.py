from pathlib import Path
import re, zipfile,shutil,sys,os,hashlib
v=Path(__file__).parent
dest=Path(os.environ["DEST"])
dest.mkdir(exist_ok=True)
def cp(p):
 q=dest/p.relative_to(v)
 q.parent.mkdir(exist_ok=True,parents=True)
 shutil.copy2(p,q)
art=set()
for name in ('compact','integrated'):
    for ext in ('.md','.pdf','.docx'):cp(v/(name+ext))
    for s in re.findall(r'\]\((figures/[^)]+)\.png\)',(v/(name+'.md')).read_text()):
        for ext in ['.png','.pdf','.svg']:art.add(v/(s+ext))
art.add(v/'figures/framework17.drawio')
assert len(art)==31
for p in art:cp(p)
for rel in ('修订与复核.md','复现说明.md','checks19.json','study/map37.pt','study/map37.json','frozen16.sha256','study/x17/summary19.csv','study/x17/paired19.csv','study/x17/summary_guards.csv','study/x17/paired_guards.csv','study/x17/loss_results.csv','study/x17/miss_control.csv','study/x17/result18.csv','study/x17/public19.csv','study/x17/first_differences18.csv','study/x17/locked_sweep.csv','study/x17/paired_extra.csv','study/x17/summary_extra.csv','study/x17/paired18.csv','study/x17/public18.csv','study/x17/gradients.csv','study/x17/baselines19.csv'):cp(v/rel)
files={p.relative_to(dest):p for p in dest.rglob('*') if p.is_file() and p.suffix!='.zip' and p.name!='校验.sha256'}
for pattern in ('*.py','*.cpp','*.h','*17.sh','*18.sh','*19.sh','*.typ','input*.txt','full16.txt','short16.txt','size.json','word14.json','freeze19.sha256','guardstudy18.sha256','support17.sha256','lock18.sha256','lock17.md','sim17.md','versions.txt','study/actions3.csv.gz','study/v3/*.rep.gz','study/x17/*','study/x17/tr18/*.npz','study/x17/paired/*'):
 for p in v.glob(pattern):
    if p.is_file() and p.name not in ['early17.py','gen17.py','ship16.py','edit17.py','compile17.sh','publicmap17.py','case17.py','deliver19.py','genpub17.py'] and not (p.suffix=='.npz' and p.parent.name=='x17'):files[p.relative_to(v)]=p
tmp=Path(os.environ['W'])/'bundle.zip'
with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
 for rel,src in sorted(files.items()):z.write(src,str(Path('next')/rel))
with zipfile.ZipFile(tmp) as z:
 assert not z.testzip()
 print(len(z.namelist()),z.filename,tmp.stat().st_size)
shutil.copyfile(tmp,dest/'PAIRF_自车优先版.zip')
manifest=dest/'校验.sha256'
manifest.write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(dest))+'\n' for p in sorted(dest.rglob('*')) if p.is_file() and p!=manifest))

