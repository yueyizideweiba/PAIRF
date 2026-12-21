"""Create a bookmarked figure atlas and an overlay archive, excluding recording-level data."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import pymupdf
import pandas as pd
from docx import Document
import numpy as np

base=Path('revision')
res=base/'results'
order=[(1,'研究框架'),(2,'轨迹与区域'),(3,'预测时距'),(10,'候选轨迹'),(4,'校准'),
       (5,'预警'),(6,'动作条件风险场'),(7,'个体风险转移'),(8,'约束敏感性'),(12,'参考路径'),
       (9,'意图场景对'),(11,'信息时序')]
atlas=pymupdf.open()
toc=[]; index=[]
for i,(num,name) in enumerate(order,1):
    src,=list((base/'figures').glob(f'{num:02}_*.pdf'))
    tag=f'第一篇 图 {i}' if i<=10 else f'第二篇 图 {i-10}'
    with pymupdf.open(src) as fig:
        assert len(fig)==1 and abs(fig[0].rect.width*25.4/72-168)<.1
        atlas.insert_pdf(fig)
    toc.append([1,tag+'　'+name,i])
    index.append([i,tag,name,src.name,hashlib.sha256(src.read_bytes()).hexdigest()])
atlas.set_toc(toc)
atlas.save(base/'figures.pdf',garbage=4,deflate=True)
atlas.close()
with open(base/'figure_index.csv','w',encoding='utf-8-sig') as out:
    w=csv.writer(out);w.writerow(['图集页码','正文编号','名称','文件名','SHA256']);w.writerows(index)
for stem,nfig,ntab,npages in [('manuscript',10,4,14),('proposal',2,0,8)]:
    with pymupdf.open(base/(stem+'.pdf')) as d:
        assert len(d)==npages and all(len(p.get_text())>250 for p in d)
        assert not any('�' in p.get_text() for p in d)
    doc=Document(base/(stem+'.docx'))
    assert len(doc.tables)==ntab and len(doc.inline_shapes)==nfig
    print(stem,npages,nfig,ntab,len(doc._element.xpath('//m:oMath')))
d=pd.read_csv(res/'dense.csv.gz')
assert d.query('method=="selected"').shape[0]==13125
assert d.groupby('method').either.sum().loc[['keep','selected','unguarded']].tolist()==[672,416,392]
assert d.groupby('method').new_actor.sum().loc[['selected','unguarded']].tolist()==[0,46]
assert pd.read_csv(res/'curvature.csv').groupby('method').either.sum().loc[['keep','selected','unguarded']].tolist()==[295,165,112]
assert len(pd.read_csv(res/'windows.csv'))==20804
assert max(float(np.load(f)['online_error']) for f in res.glob('map*.npz'))<1.e-6
pairs=json.loads((res/'twins.json').read_text())
assert (pairs['n'],pairs['solvable'],pairs['n_pairs'])==(1770,866,98)
assert (pd.read_csv(res/'continuous.csv').margin<0).all()
files=[f for f in base.iterdir() if f.suffix in {'.md','.py','.docx','.pdf','.typ','.csv'}]
files+=list((base/'figures').glob('*.*'))
files+=[f for f in res.iterdir() if f.suffix in {'.csv','.pt','.json'} and f.name!='windows.csv']
files+=[res/'twin.npz']
files+=[Path(x) for x in ('README.md','tests/test_velocity_revision.py','experiments/levelx_adapter.py',
    'experiments/solver/analytic_contact.py','experiments/solver/paired_braking.py',
    'experiments/prediction/qtp_velocity.py','experiments/prediction/metrics.py',
    'experiments/prediction/predictor_qtp.py','experiments/prediction/model_cqr.py',
    'experiments/prediction/conformal.py')]
dest=base/'research_bundle.zip'
with ZipFile(dest,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
    for f in sorted(files):
        z.write(f,str(Path('risk_avoidability')/f))
with ZipFile(dest) as z:
    assert z.testzip() is None
    print('Archive OK',len(z.namelist()),dest.stat().st_size)
