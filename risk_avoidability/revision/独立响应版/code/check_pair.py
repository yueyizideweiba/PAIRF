"""Verify identical captions, raster media bytes and vector sources."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import re
p=Path(__file__).resolve().parent.parent
source=[]
for stem in ['integrated','compact']:
 md=(p/(stem+'.md')).read_text()
 images=re.findall(r'!\[(.*?)\]\((figures/[^)]+\.png)\)',md)
 with ZipFile(p/(stem+'.docx')) as doc:
    hashes=sorted(sha256(doc.read(f)).hexdigest()for f in doc.namelist()if f.startswith('word/media/'))
    assert hashes==sorted(sha256((p/a).read_bytes()).hexdigest() for _,a in images)
 text=(p/(stem+'.typ')).read_text()
 for _,a in images:assert a[:-4]+'.svg' in text
 assert len(images)==11
 source.append(images)
assert source[0]==source[1]
for i,(_,a) in enumerate(source[0],1):
 print(i,a,sha256((p/a).read_bytes()).hexdigest(),sha256((p/a).with_suffix('.svg').read_bytes()).hexdigest())
print('All figure sources, captions and embedded media match.')
