"""Fetch the exact public source commits and only the needed published weight members."""
from pathlib import Path
import hashlib,zipfile,subprocess,os,sys,tempfile

root=Path(os.getenv('PAIR_EXTERNAL',Path.home()/'.cache/pair-field'))
gs='0ee2542eb28e50948cae8561332365d5f76e29d4'
dr='4d029c44441034eb76dfa3e667135c1a59f0f96e'
data='https://data.4tu.nl/file/9caa1e6c-9abd-4e36-ae28-c9ea4542d940/a53d98e7-6403-45dd-a1dd-3f3f9f4b9915'
source=root/('GSSM-'+gs)
def get(url,path,span=None):
    cmd=['curl','-fLsS','--max-time','125','--retry','3']
    if span:cmd+=['-r',span]
    subprocess.run(cmd+[url,'-o',str(path)],check=True)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

weights={'SafeBaseline':'48df828ef6725668d32ea109a5307e095bd07e2458d0d3413ae401cc16202901',
         'ArgoverseHV':'f33ad07e2844e08fcc8e32b6529c41a6e748ba7eee63e18ec387cc89f0dcea1c',
         'highD':'1d9fb3d8ad7ab0749c5bd4899be224e18ea07395742f55d466cc1e90c9fcbea9',
         'SafeBaseline_ArgoverseHV_highD':'e0096bf0661490187314d08dfa9eed70b2d6d1531374fa83a26360d0e0d1c6fe'}

def prepare_env():
    from importlib.metadata import distributions
    packages={'highway-env':'1.12.2','gymnasium':'1.4.0','pygame':'2.6.1','farama-notifications':'0.0.6'}
    dest=root/'env'
    have={q.metadata['Name'].lower().replace('_','-'):q.version for q in distributions(path=[str(dest)])}
    if not all(have.get(k)==v for k,v in packages.items()):
        subprocess.run([sys.executable,'-m','pip','install','--no-deps','--upgrade','--target',str(dest),
                        *[k+'=='+v for k,v in packages.items()]],check=True)

def fetch():
    root.mkdir(exist_ok=True,parents=True)
    if not (root/'gssm.zip').exists():get(f'https://codeload.github.com/Yiru-Jiao/GSSM/zip/{gs}',root/'gssm.zip')
    assert digest(root/'gssm.zip')=='c58ccfa13464426fbb8b6f8367bcb3966b7cb2bb8ba200717981f216018d6974'
    with zipfile.ZipFile(root/'gssm.zip') as archive:
        for name in archive.namelist():
            if name.endswith(('.py','LICENSE','readme.md')):archive.extract(name,root)
    if not (root/'pde_solver.py').exists():get(f'https://raw.githubusercontent.com/SAS-HKU/DRIFT/{dr}/src/pde_solver.py',root/'pde_solver.py')
    assert digest(root/'pde_solver.py')=='26ce06bedeb9e8ee3942ef16985a6cb4242570d21628778f9efc1c805445b0e4'
    if all((root/(k+'.pth')).exists() and digest(root/(k+'.pth'))==h for k,h in weights.items()):
        return
    # HTTP 206 archive ranges. Reconstruct a sparse local zip and validate each member's CRC.
    size=768796858
    with tempfile.TemporaryDirectory(dir=root) as d:
        tmp=Path(d)/'chunk'
        target=Path(d)/'archive.zip'
        get(data,tmp,'-450000')
        with target.open('wb') as f:
            f.seek(size-tmp.stat().st_size);f.write(tmp.read_bytes())
        with zipfile.ZipFile(target) as z:
            wanted=[i for i in z.infolist() if '/current/model_final' in i.filename]
        assert len(wanted)==4
        for i in wanted:
            dest=root/(i.filename.split('/')[1]+'.pth')
            off=i.header_offset
            get(data,tmp,f'{off}-{off+i.compress_size+512}')
            with target.open('r+b') as f:
                f.seek(0 if tmp.stat().st_size==size else off);f.write(tmp.read_bytes())
            with zipfile.ZipFile(target) as z:dest.write_bytes(z.read(i))
            print(i.filename,digest(dest),flush=True)

    for k,h in weights.items():
        if digest(root/(k+'.pth'))!=h:raise ValueError('Unexpected weight file '+k)

if __name__=='__main__':
    fetch()
    if '--env' in sys.argv:prepare_env()
