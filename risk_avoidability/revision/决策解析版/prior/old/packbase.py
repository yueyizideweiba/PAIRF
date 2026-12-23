from pathlib import Path
import os,zipfile,sys
d=Path(os.environ['D']);o=Path(os.environ['O'])
with zipfile.ZipFile(o/'PAIRF_实验与复现.zip') as z,zipfile.ZipFile(d/'study/base.zip','w',compression=zipfile.ZIP_DEFLATED) as out:
 for f in z.infolist():
    k=Path(f.filename)
    if f.is_dir() or '..' in k.parts or k.is_absolute():continue
    if not (k.suffix in ['.cpp','.h','.hpp','.py','.sh','.pt','.yaml','.json'] or k.name in ('README.md','requirements.txt','LICENSE')): continue
    if k.parts[0]=='field25' and len(k.parts)>2:continue
    if k.parts[0]=='field20' and len(k.parts)>2 and k.parts[1] not in ('study','third_party'):continue
    if k.parts[0] not in ('risk_avoidability','field20','field25'):continue
    out.writestr(f.filename,z.read(f))
