from pathlib import Path
import os,sys,zipfile,hashlib,shutil,json
V=Path(__file__).parent
P=Path(os.environ['DEST'])
A=P/'闭环复核'
checks=json.loads((V/'checks16.json').read_text())
assert checks['table_values']==168 and checks['docx_preview']
A.mkdir(exist_ok=True)
def copy(src,rel):
    target=A/rel
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,target)
    assert target.read_bytes()==src.read_bytes()
for stem in ['integrated','compact']:
    for end in ['.md','.pdf','.docx']:copy(V/(stem+end),stem+end)
for f in (P/'figures').iterdir():
    if f.is_file():copy(f,Path('figures')/f.name)
for n in ['checks16.json','复核说明.md','protocol16.md']:copy(V/n,n)
for n in ['size.json','word14.json','edit16.py','check16.py','retain16.sh','retain16.py','trigger16.py','matched16.sh','matched16.py','results16.py','review16.py','compile16.sh']:copy(V/n,Path('code')/n)
base=Path('study/x15')
for p in (V/base).iterdir():
    if p.name.endswith(('16.csv','exchangeretain.csv','16.sha256','16.jsonl.gz')):copy(p,base/p.name)
assert len(list((A/base).glob('*exchangeretain.csv')))==10
f=A/'PAIRF_闭环复核.zip'
lst=sorted(k for k in A.rglob('*') if k.is_file() and k.name not in (f.name,'校验.sha256'))
with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for k in lst:z.write(k,k.relative_to(A))
with zipfile.ZipFile(f) as z:
    assert z.testzip()==None and len(z.namelist())==len(lst)
    for k in lst:assert z.read(k.relative_to(A).as_posix())==k.read_bytes()
(A/'校验.sha256').write_text(''.join(hashlib.sha256(k.read_bytes()).hexdigest()+'  '+k.relative_to(A).as_posix()+'\n' for k in lst+[f]))
print(f,len(lst),f.stat().st_size)
