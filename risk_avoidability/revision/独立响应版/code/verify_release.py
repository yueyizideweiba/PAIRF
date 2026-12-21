"""Check manuscript assets, site links and paired study invariants without running a simulator."""
import re,subprocess,sys,gzip
from pathlib import Path
from urllib.parse import unquote
from html.parser import HTMLParser
from collections import Counter
import pandas as pd
import cv2
from PIL import Image
base=Path(__file__).resolve().parent.parent
class Resources(HTMLParser):
    def handle_starttag(self,tag,attrs):
        for k,x in attrs:
            if k not in ('href','poster','src') or not x or x.startswith(('#','http','data:','mailto:')):continue
            path=(page.parent/unquote(x.split('#')[0])).resolve()
            assert path.is_relative_to(base) and path.is_file(),(page,x)
            links.add(path)
links=set()
for page in (base/'index.html',base/'carla/index.html',base/'crash/index.html'):
    Resources().feed(page.read_text())
print('Valid offline resources',len(links))
for d in ('carla','crash'):
 for p in sorted((base/d).glob('*.mp4')):
    c=cv2.VideoCapture(str(p));n=int(c.get(7));fps=c.get(5)
    assert n>20 and fps>0 and c.read()[0];c.set(1,n-1);assert c.read()[0];c.release()
    with Image.open(p.with_suffix('.gif')) as gif:
        assert gif.n_frames>20
        print(p.name,n,'frames',fps,'fps',gif.n_frames,'GIF frames')
for f in ('check_pair.py','verify13.py'):
    subprocess.run([sys.executable,str(base/'code'/f)],check=True)
for d,files in [('study/old',None),('study/backup_test',['rule.sha256']),('carla',['agency.sha256','frozen.sha256','joint.sha256','tail.sha256','extension.sha256']),('carla/rejected',['../invalid_layout.sha256']),('crash',None),('public',['checksums.sha256','frozen.sha256'])]+[('study/'+d,['frozen.sha256']) for d in ('.','extended','anticipatory','continuous','confirmation')]:
    here=base/d
    subprocess.run(['sha256sum','--quiet','-c',*(files or [f.name for f in here.glob('*.sha256')])],cwd=here,check=True)
print('Frozen file verification PASS')
for f,n in [('old',230400),('.',49152),('extended',61440),('anticipatory',61440),('continuous',61440),('confirmation',61440),('backup_test',40960)]:
    r=0
    for path in (base/'study'/f/'results').glob('*.csv.gz'):
        with gzip.open(path) as fd:r+=sum(1 for _ in fd)-1
    assert r==n,(f,r)
    print(f,r)
p=pd.read_csv(base/'public/multistep.csv');assert len(p)==20 and p.choices_changed.gt(0).sum()==16 and p.events.str.contains('"6-11": 42').all()
z=pd.read_csv(base/'study/backup_test/effects.csv')
assert z[(z.policy=='guard')&(z.metric=='ego')].net.tolist()==[-15,-9,-18,-16]
assert z[(z.policy=='guard')&(z.metric=='new')].net.tolist()==[1,7,1,4]
a=pd.read_csv(base/'crash/response.csv')
for delay,count in ((.7,0),(1.1,48)):
 v=a[(a['mode']=='pairf')&a.warm&a.backup&(a.delay==delay)]
 assert len(v)==144 and v.overlap.sum()==count
assert len(pd.read_csv(base/'carla/results.csv'))==66
print('Study checks PASS')
