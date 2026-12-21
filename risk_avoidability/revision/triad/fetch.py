"""Fetch a pinned EA source tree, checking each Git blob before import."""
from pathlib import Path
import concurrent.futures as cf,hashlib,requests,time
pin='0a7c1e4c726033b055cd612950cbdd577f70f8b2'
url='AutoChengh/evasive-acceleration'
def download(row):
    name=row['path'];p=Path('external')/name;p.parent.mkdir(parents=True,exist_ok=True)
    for i in range(4):
        try:
            data=requests.get(f'https://raw.githubusercontent.com/{url}/{pin}/{name}',timeout=18).content
            if not hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()==row['sha']:
                raise ValueError(f'Git blob mismatch for {name}')
            p.write_bytes(data);return
        except Exception as e: time.sleep(1)
    raise RuntimeError(f'Download or hash verification failed for {name}')
if __name__=='__main__':
    t=requests.get(f'https://api.github.com/repos/{url}/git/trees/{pin}?recursive=1',timeout=30).json()
    with cf.ThreadPoolExecutor(8) as pool:
        list(pool.map(download,[r for r in t['tree'] if r['type']=='blob' and r['path'].startswith(('src/','examples/','README','LICENSE','requirements','pyproject'))]))
