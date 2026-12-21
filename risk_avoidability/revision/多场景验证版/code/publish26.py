from pathlib import Path
import os,sys,zipfile,shutil,tempfile,hashlib,importlib.metadata as meta,platform
x=Path(__file__).resolve().parent
r,v,d=map(lambda k:Path(os.environ[k]).resolve(),['R','V','O'])
archives=['carla','real','public','public_worst','public_worst_check']
def copy(f,folder):
    folder.mkdir(parents=True,exist_ok=True)
    to=folder/f.name
    if to.exists() and to.read_bytes()==f.read_bytes():return
    t=to.with_name(to.name+'.part')
    shutil.copyfile(f,t)
    os.replace(t,to)
def many(base,patterns):
    return sorted({p for g in patterns.split() for p in base.glob(g) if p.is_file() and not set(p.parts)&{'__pycache__','.git','.pytest_cache'}})
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
zipped= set()
def add(z,f,arc):
    path=str(arc)
    assert path not in zipped,path
    zipped.add(path)
    z.write(f,path,compress_type=zipfile.ZIP_STORED if f.suffix in ['.png','.mp4','.webm','.gif','.gz','.zip','.npz','.docx'] else zipfile.ZIP_DEFLATED)
def release(tag,source):
    global zipped
    zipped=set()
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='pack26-') as tmp:
        dest=Path(tmp)/('PAIRF_'+tag+'.zip')
        with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:source(z)
        with zipfile.ZipFile(dest) as z:assert z.testzip() is None
        copy(dest,d)
        print(dest.name,len(zipped),dest.stat().st_size,flush=True)
papers=many(x,'integrated.pdf integrated.md integrated.typ integrated.docx compact.pdf compact.md compact.typ compact.docx')
assert len(papers)==8
skip='snapshot25.sh snapshot_wait.sh stage25.py fit25.py'.split()
codes=[p for p in many(x,'*.py *.cpp *.sh word14.json size.json') if p.name not in skip+['obs26.py']]
stats=[f for f in many(x,'*.csv freeze*.txt *.log checks.json expected26.sha256 versions26.txt') if f.name not in ('sizes.log','ws.log')]
models=many(v/'study','map37.* blind37.* actions3.csv.gz accuracy3.csv.gz network5/* x17/paired/* v3/*.rep.gz x21/* x21pub/**/* sensitivity3.csv rank4.csv.gz')
def sync():
    for f in papers:copy(f,d)
    for f in many(x,'figures/*'):copy(f,d/'figures')
    for f in codes+many(r,'experiments/solver/pairf_history.py experiments/solver/pairf_reselection.py tests/test_pairf_history.py tests/test_pairf_reselection.py'):copy(f,d/'code')
    for f in stats+many(v/'study','map37.* x21/final_*.csv x21pub/summary.csv x21pub/smarttraffic.csv'):
        if f.parent.name=='x21' and len(f.name.split('_'))>2:continue
        copy(f,d/'study')
    for f in many(x,'results/*.csv.gz'):copy(f,d/'study/results')
    for f in many(v/'study/network5','wide.*'):copy(f,d/'study/network5')
    assert all(digest(f)==digest(d/f.name) for f in papers)
def pack(z):
    for f in many(r/'revision/联动验证版','study/traces/*.npz'):
        add(z,f,'field25/study/traces/'+f.name)
    for f in papers+stats+codes+many(x,'figures/* results/*.csv.gz'):
        add(z,f,'field25'/f.relative_to(x))
    for f in many(d,'index.html 复核说明.md '+' '.join(a+'/**/*' for a in archives)):
        add(z,f,'field25'/f.relative_to(d))
    for f in models+many(v,'*.py *.cpp *.cu *.h *.txt *.sh *.md third_party/tum/**/*'):
        add(z,f,'field20'/f.relative_to(v))
    for f in many(r,'*.py README.md experiments/**/* tools/**/* tests/**/* runs/*.py revision/*.py revision/paper/**/* revision/triad/**/*'):
        if f.suffix in ['.py','.cpp','.h','.cu','.sh','.md','.yaml','.toml'] and 'third_party' not in f.parts:
            add(z,f,'risk_avoidability'/f.relative_to(r))
    add(z,x/'使用说明.txt','使用说明.txt')
def display(z):
    for f in many(d,'index.html 复核说明.md integrated.pdf compact.pdf carla/**/* real/**/* public/README.md public_worst_check/README.md'):
        add(z,f,'PAIRF'/f.relative_to(d))
if __name__=='__main__':
    for job in sys.argv[1:]:
        if job=='study':release('实验与复现',pack)
        elif job=='display':release('动态展示',display)
        elif job=='sync':sync()
        else:raise ValueError(job)
