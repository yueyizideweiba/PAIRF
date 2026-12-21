from pathlib import Path
import shutil,os,zipfile,re,hashlib,sys
D=Path(os.environ['D']);R=Path(os.environ['R']);W=Path.cwd()
old=R/'revision/自车优先版'
def write(p,d):
    d.parent.mkdir(exist_ok=True,parents=True)
    if not d.is_file() or p.read_bytes()!=d.read_bytes():
        t=d.with_name(d.name+'.new')
        shutil.copyfile(p,t); t.replace(d)
    assert d.read_bytes()==p.read_bytes(),d
def publish():
 for stem in ['integrated','compact']:
    for suffix in ['md','docx','pdf']:
        p=Path(stem+'.'+suffix);write(p,D/p)
 for name in sorted(set(re.findall(r'\]\((figures/[^)]+)\.png\)',(D/'integrated.md').read_text()+(D/'compact.md').read_text()))):
    for ext in ['png','svg','pdf']+(['drawio'] if name.endswith('framework21') else []):
        p=Path(name+'.'+ext);write(p,D/p)
 for p in [R/'experiments/solver/pairf_reselection.py',R/'tests/test_pairf_reselection.py',Path('confidence23.py'),Path('reserve21.py'),Path('policy21pub.py')]:
    write(p,D/'code'/p.name)
 for p in Path('study/x21').glob('*.csv'):
    if p.stem.count('_')==1 and p.name.split('_')[0] in ('final','paired','locked','matched','cautious','conservative'):write(p,D/'study'/p.name)
 for p in Path('study/x21pub').iterdir():
    if p.name.endswith(('.md','.csv')) and not p.name.startswith('screen_'):write(p,D/'study/public'/p.name)
 for p in Path('study').glob('map37.*'):write(p,D/p)
def archives():
 def check(t):
    with zipfile.ZipFile(t) as z:
        assert z.testzip() is None
        assert len(set(z.namelist()))==len(z.namelist())
        print(t.name,len(z.namelist()),t.stat().st_size,flush=True)
 def finish(t):
    check(t)
    write(t,D/t.name)
    check(D/t.name)
 tmp=Path('/dev/shm/PAIRF_闭环展示.zip')
 with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for p in [D/'index.html',D/'integrated.pdf',D/'compact.pdf',D/'复核说明.md',*sorted((D/'media').glob('*')),*sorted((D/'carla').glob('carla.*'))]:
        z.write(p,'PAIRF/'+str(p.relative_to(D)))
 finish(tmp)
 extra={}
 for pat in ['*.py','*.cpp','*21*.sh','run23pub.sh','*.before21','size.json','word14.json','input*.txt','integrated.typ','compact.typ','study/map37.*','study/x21/**/*','study/x21pub/**/*','audit24.sh']:
    for p in W.glob(pat):
        if p.is_file() and not p.name.startswith(('deliver24','accept24','trim23')) and not p.suffix in ['.so','.pyc']:
            extra['next/'+str(p.relative_to(W))]=p
 for pat in ['figures/*','study/traces/*','复核说明.md','checks.json','integrated.*','compact.*','carla/*']:
    for p in D.glob(pat):
        if p.is_file():extra['next/'+str(p.relative_to(D))]=p
 for p in ('experiments/solver/pairf_reselection.py','tests/test_pairf_reselection.py'):extra['risk_avoidability/'+p]=R/p
 tmp=Path('/dev/shm/PAIRF_实验与复现.zip')
 with zipfile.ZipFile(old/'PAIRF_自车优先版.zip') as prev,zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for k in prev.namelist():
        if k not in extra and not k.startswith('next/figures/') and not k.endswith(('.pyc','.so')):
            z.writestr(k,prev.read(k))
    for k,p in sorted(extra.items()):z.write(p,k)
 finish(tmp)
if __name__=='__main__':
    publish()
    if 'archive' in sys.argv:archives()
