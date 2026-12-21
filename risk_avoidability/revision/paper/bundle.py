"""Validate the paper, export a font-checked atlas and make a project overlay."""
from pathlib import Path
import csv, hashlib, json, re
from zipfile import ZipFile, ZIP_DEFLATED
from docx import Document
from verify_revision import check
from importlib.metadata import version
import numpy as np
import pandas as pd
import pymupdf as pdf
from matplotlib.font_manager import findfont

base=Path('revision/paper')
study=base/'study'
res=base.parent/'results'
book=pdf.open()
toc=[];index=[]
def figures_in(stem):
    names=re.findall(r'!\[.*?\]\(figures/(.+?)\.png\)',(base/(stem+'.md')).read_text())
    return {name:str(i+1) for i,name in enumerate(names)}
short=figures_in('manuscript')
long=figures_in('manuscript15')
labels=['跟驰时制动改变谁的风险','PAIRF 的预测与决策过程','预测与两类覆盖','同一路径下的接触变化',
        '环岛制动的预测车位','从实测轨迹检查候选','保持路径的场强、间距异常与三秒连续暴露','实测后车接近并接触自车',
        '环岛同一时距的保持与制动车位','留出录像的两个自车位置','连续暴露改变闭环结果的正例和反例','低速航向与车体相交',
        '路径与制动交叉回放','四车切入与交叉工况下的两种选档结果','三类冲突的瞬时暴露与动作终点']
files=[base/'figures'/(stem+'.pdf') for stem in sorted(set(short)|set(long))]
assert len(files)==len(labels)==15
for i,(path,label) in enumerate(zip(files,labels)):
    with pdf.open(path) as d:
        p=d[0]
        fonts=set(v[3].split('+')[-1] for v in p.get_fonts())
        assert fonts=={'SimSun'} and abs(p.rect.width*25.4/72-176)<.01
        assert len(d)==1 and '�' not in p.get_text()
        assert all(path.with_suffix('.'+e).is_file() for e in ['svg','png'])
        page=book.new_page(width=p.rect.width,height=p.rect.height+26)
        page.show_pdf_page(pdf.Rect(0,0,p.rect.width,p.rect.height),d,0)
        page.insert_font(fontname='ss',fontfile=findfont('SimSun'))
        prefix='  '.join(t+'图 '+m[path.stem] for t,m in [('短版',short),('长版',long)] if path.stem in m)
        title=(prefix or '复核图 '+path.stem.split('_')[0])+'    '+label
        page.insert_text((9,p.rect.height+17),title,fontsize=10,fontname='ss',color=(.08,.17,.24))
        toc.append([1,title,i+1])
        index.append([i+1,title,path.name,'SimSun',round(p.rect.height*25.4/72,1),hashlib.sha256(path.read_bytes()).hexdigest()])
book.set_toc(toc)
book.subset_fonts()
book.save(base/'figures.pdf',garbage=4,deflate=True)
with (base/'figure_index.csv').open('w',encoding='utf-8-sig') as out:
    w=csv.writer(out);w.writerow(['图集页码','名称','文件','字体','高度毫米','SHA256']);w.writerows(index)
s=(base/'manuscript.md').read_text()
pages=s.split('<!--page-->')
assert len(pages)==11
with pdf.open(base/'manuscript.pdf') as d:
    assert len(d)==11
    for pg,part in zip(d,pages):
        title=part.strip().splitlines()[0].lstrip('# ').replace('　','')
        content=re.sub(r'\s','',pg.get_text())
        assert title in content and len(content)>700 and not any(i in content for i in ['�','¿','\\mathrm','\\left'])
doc=Document(base/'manuscript.docx')
assert len(doc.tables)==4 and len(doc.inline_shapes)==9
assert len(doc._element.xpath('//m:oMathPara'))==10
score=pd.read_csv(study/'windows.csv')
assert len(score)==20804 and score.feasible.sum()==19010 and score.complete.sum()==13125
w=np.maximum(score[['R0'+str(i) for i in range(4)]].values,score[['R1'+str(i) for i in range(4)]].values)
assert [(w[:,:i].min(1)<=.05).sum() for i in (1,2,4)]==[18343,18747,19019]
dense=pd.read_csv(study/'dense.csv.gz')
q=dense.groupby('method')[['either','new_actor','saved','induced']].sum()
assert q.loc[['keep','unguarded','selected']].values.tolist()==[[672,0,0,0],[381,33,294,3],[401,0,271,0]]
a=pd.read_csv(study/'quota.csv')
assert a.groupby('rule')[['brake','either','new_actor']].sum().values.tolist()==[[801,401,0],[801,388,14]]
assert pd.read_csv(study/'curvature.csv').groupby('method').either.sum().loc[['keep','unguarded','selected']].tolist()==[295,107,156]
assert pd.read_csv(study/'robust.csv').either.tolist()==[401]*4
assert pd.read_csv(study/'api.csv')[['pair_error','raw_error']].values.max()<1.e-6
checks=[]
for f in sorted((base/'cache').glob('field_*.npz')):
    g=np.load(f)
    o,b,c,e,h,delta=g['scores']
    assert np.isfinite(g['scores']).all() and np.all((e<=c)&(c<=b)&(e<=h)&(h<=b))
    np.testing.assert_allclose(delta,b-h,atol=1e-6)
    checks.append([f.stem,b.size,int(g['mask'].sum()),*g['raw'].tolist()])
pd.DataFrame(checks,columns='case cells initial_overlap O R0 Ac Ae Ag delta'.split()).to_csv(study/'grids.csv',index=False)
summary=dict(atlas_plates=len(files),**check(),
             cells=sum(r[1] for r in checks),versions={k:version(k) for k in ['matplotlib','scipy','numpy','pandas','torch','typst','pymupdf','python-docx','pypandoc_binary','pyproj','shapely','opencv-python','scikit-learn']})
(base/'checks.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
print(summary,flush=True)
archive=base/'paper_bundle.zip'
paths=[p for p in base.iterdir() if p.is_file() and p.suffix not in {'.zip','.tmp','.sha256'} and p.name not in ('comparison.pdf','comparison.typ','appendix.py')]
paths+=list((base/'cache').glob('gssm_*.npy'))+list((base/'cache').glob('drift_*.npy'))
paths+=list((base/'assets').glob('*.png'))+list((base/'cache/coherent').glob('*.json'))
paths+=list(study.glob('*.*'))+[f.with_suffix('.'+ext) for f in files for ext in ('pdf','svg','png')]+list((base/'cache').glob('field_*.npz'))
paths+=[res/k for k in ['region.json','full_37.pt','full_37.json','prediction.csv','coverage.csv','paired.csv','bins.csv','replication.csv','warning.csv','windows.csv']]
paths+=list(res.glob('map_*.npz'))+list((res/'replay').glob('*.json'))
paths+=[base.parent/k for k in ['replicate.py','evaluate.py','train.py','replay.py','dense.py','curvature.py','statistics_report.py','prepare.py','fields.py']]
paths+=[Path(p) for p in ['tests/test_paired_transition.py','experiments/solver/path_contact.cu','experiments/solver/path_contact.py','experiments/solver/paired_braking.py','experiments/solver/analytic_contact.py','experiments/prediction/qtp_velocity.py','experiments/prediction/metrics.py','experiments/prediction/predictor_qtp.py','experiments/prediction/conformal.py','experiments/levelx_adapter.py','tests/test_path_contact.py','tests/test_velocity_revision.py','runs/journal_infer.py','runs/journal/tables/cases.csv']]
paths+=[res/f'{name}.pt' for name in ('full_17','full_73','direct_37','no_anchor_37','no_neighbors_37')]
paths+=[Path('runs/journal')/a for a in ('GRU.pt','Transformer.pt')]
paths+=[Path('runs/journal_baselines.py')]
paths+=list((base/'cache').glob('benchmark_*.npz'))
paths+=[Path(p) for p in ['tests/test_comparison.py','experiments/solver/comparison.py','experiments/solver/comparison.cu']]
paths+=list((base/'cache').glob('plates_*.npz'))
paths+=[Path('experiments/solver/pairf.py'),Path('tests/test_pairf.py')]
paths+=[Path('experiments/solver/exposure.py'),Path('experiments/solver/exposure.cu'),Path('tests/test_exposure.py')]
for pattern in ['continuous_*.npz','rollout_*.npz']:
    paths+=list((base/'cache').glob(pattern))
paths+=list((base/"figures").glob("audit_exposure.*"))
assert len(set(paths))==len(paths)
with ZipFile(archive,'w',compression=ZIP_DEFLATED,compresslevel=5) as z:
    for f in sorted(paths):z.write(f,str(Path('risk_avoidability')/f))
with ZipFile(archive) as z:
    assert z.testzip() is None
    print('OK',len(z.namelist()),archive.stat().st_size)
def sha(p):
    with p.open('rb') as fp:
        h=hashlib.sha256()
        for part in iter(lambda:fp.read(1024*1024),b''):h.update(part)
        return h.hexdigest()
(base/'release.sha256').write_text(''.join(sha(base/k)+'  '+k+'\n' for k in
    ['manuscript.pdf','manuscript.docx','manuscript15.pdf','manuscript15.docx','figures.pdf','paper_bundle.zip']))
