"""Assemble both offline distributions and verify HTML, Markdown and hashes."""
from pathlib import Path
import zipfile,hashlib,os,re,posixpath
base=Path(os.environ['D'])
manifest=base/'校验.sha256'
files=[p for p in sorted(base.rglob('*')) if p.is_file() and p!=manifest and '__pycache__' not in p.parts and not (p.parent==base and p.suffix=='.zip')]
def hashfile(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
manifest.write_text(''.join(hashfile(p)+'  '+str(p.relative_to(base))+'\n' for p in files))
print('manifest',len(files),flush=True)
small=[p for p in files if (p.parent==base and p.suffix in ('.html','.pdf','.docx','.md') and p.stem not in ('compact','integrated') or p.parent==base and p.suffix in ('.pdf','.docx')) or (p.parent.name in ('carla','public') and p.suffix in ('.mp4','.gif','.png')) or p.name in ('check.csv','check_summary.txt','README.md','paired.csv','forward_changes.csv','aligned_counts.csv','outside.csv','map_check.txt','verify.log','forward_counts.csv','summary.csv','actual.csv','guard_summary.csv','peaks6387.csv','demo.csv','revisit.csv','blind.csv','repeat.csv','panel.csv','road_check.txt','audit_time.log','audit_check.log','guard_contrasts.csv')]
def kit(p):
    return p in small
for name,content in [('PAIRF_网页与论文',small),('PAIRF_交互推演版',[*files,manifest])]:
 names=set(p.relative_to(base).as_posix() for p in content)
 def resolve(k,u):
    return posixpath.normpath(posixpath.join(posixpath.dirname(k),u))
 with zipfile.ZipFile(base/(name+'.zip'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
  for p in content:
   k=p.relative_to(base).as_posix()
   if content is small and p.suffix=='.md':
    s=p.read_text()
    s=re.sub(r'\[([^]]+)\]\(([^)]+)\)', lambda m:m[0] if resolve(k,m[2]) in names or '://' in m[2] else m[1]+'（见完整包）',s)
    if p.name=='README.md':
        s='> 当前为离线展示包。重跑所需脚本、权重及原始记录见完整实验包。\n\n'+s
    z.writestr(k,s);continue
   store=p.suffix in ('.docx','.gif','.tar','.gz','.mp4','.png','.zip')
   z.write(p,k,compress_type=zipfile.ZIP_STORED if store else zipfile.ZIP_DEFLATED)
 with zipfile.ZipFile(base/(name+'.zip')) as z:
  assert not z.testzip()
  page=z.read('index.html').decode()
  for attr in re.findall(r'(?:src|href|poster)="([^"]+)"',page):
    assert attr.startswith('#') or attr in names,attr
  for video in re.findall("path:'([^']+)'",page):
    assert all(video+ext in names for ext in ('.mp4','.png','.gif'))
  for k in ('复核说明.md','carla/README.md','public/README.md','release/README.md'):
    for dest in re.findall(r'\[[^\]]+\]\(([^)]+)\)',z.read(k).decode()):
     assert '://' in dest or resolve(k,dest) in names or any(q.startswith(resolve(k,dest)+'/') for q in names),(k,dest)
  print(name,len(z.namelist()),round((base/(name+'.zip')).stat().st_size/2**20,1),'MiB',flush=True)
