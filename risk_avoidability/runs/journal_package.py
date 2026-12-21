"""Validate the publication assets and build a bookmarked PDF, an offline index and ZIP."""
from pathlib import Path
import hashlib,zipfile,io,json,html,shutil,csv,re,sys
import xml.etree.ElementTree as ET
import fitz
import pandas as pd
import numpy as np
from PIL import Image

root=Path('runs/journal')
groups=[
('框架与方法',[
('研究总体框架','轨迹预测、风险表征与可规避性判定'),
('QTP框架1','运动条件多模态分位数预测网络'),
('模态外接触风险','模态外接触的条件概率与加权贡献'),
('知识图谱架构','时序知识图谱与双通道修正')]),
('轨迹预测',[
('fig_prediction_compare_zh','运动学与学习基线的误差比较'),
('分时距预测误差','首选轨迹位置误差随预测时距的变化'),
('预测轨迹对照','四类道路场景的候选和实测轨迹'),
('覆盖率','分数据集的逐时刻与全时域覆盖率'),
('机动识别与模态外校准','机动代理分类与终点失配校准'),
('QTP模块消融','三次独立训练的模块消融')]),
('留出录像风险识别',[
('holdout_roc_zh','四数据集风险识别 ROC'),
('holdout_metrics_zh','检出率、平均提前量及连续预警覆盖率'),
('holdout_ttw_zh','预警范围与命中区间的提前量'),
('holdout_timeline_zh','逐时刻风险分值与冲突代理区间'),
('按录像重采样置信区间','录像分层重采样的 95% 置信区间')]),
('道路场景与风险场',[
('数据集场景','四数据集正射影像与实测轨迹'),
*[(f'QTP预测与安全场_{ds}',f'{ds} 的预测分布与保持动作风险场') for ds in ['highD','inD','rounD','exiD']],
('不同自车假设','静止、保持和最低风险紧急动作')]),
('动作空间与风险分级',[
('摩擦圆1','制动时的剩余横向能力'),
('摩擦圆2','车辆上限与候选动作集'),
('组合机动计算','组合机动约束与横移过程'),
('分级2','固定阈值下的分级规则'),
('分级','环岛案例的四个判定时刻'),
('可规避集时序演化1','风险场与可行动作的时间演化'),
('可规避集时序演化2','同一场景的自车候选轨迹')]),
('案例及敏感性分析',[
*[(ds+'三行案例',ds+' 三个案例的风险场、时序与轨迹') for ds in ['highD','inD','rounD','exiD']],
('fig_extra_phase_timeline_zh','十二个案例的相态时间线'),
('相态演化','各案例的相态构成'),
('fig_extra_eps_sensitivity_zh','风险预算与相态占比的关系'),
('fig_gate_arms_zh','预算修正与持续性门控的四组对照')])]
def audit_data():
    checks=[]
    for path in (root/'benchmark_3s').glob('*.json'):
        cs=json.loads(path.read_text())['cases']
        for c in cs:
            checks.append(dict(dataset=c['dataset'],recording=c['recording'],ego=c['ego'],start=c['start'],n=len(c['rows']),abs_error=c['rows'][0]['check']))
    df=pd.DataFrame(checks)
    assert len(df)==168 and df.n.sum()==20804 and df.abs_error.max()<1e-6
    df.to_csv(root/'tables'/'solver_checks.csv',index=False)
    cases=pd.read_csv(root/'tables'/'cases.csv')
    assert len(cases)==1499 and cases.haz.sum()==95
    fields=[]
    for p in root.glob('*_*_*.npz'):
        ds,j,i=p.stem.split('_')
        c=cases[cases.dataset==ds]
        e=c.ego.unique()[int(j)]
        r=c[c.ego==e].iloc[int(i)]
        with np.load(p) as z:
            assert all(np.isfinite(z[k]).all() for k in ('keep','best','static'))
            fields.append(dict(dataset=ds,ego=e,frame=r.frame,keep=r.keep,emergency=r.emergency,
                         error_keep=abs(z['keep'][31,49]-r.keep),error_emergency=abs(z['best'][31,49]-r.emergency)))
    df=pd.DataFrame(fields)
    assert len(df)==15 and df[['error_keep','error_emergency']].max().max()<1e-5
    df.to_csv(root/'tables'/'field_checks.csv',index=False)
    for f in ['ablation','ablation_summary']:
        shutil.copyfile(Path('runs/qtp_study')/(f+'.csv'),root/'tables'/(f+'.csv'))
    assert len(pd.read_csv(root/'tables'/'prediction.csv'))==25
    assert len(list((root/'benchmark_3s').glob('*.json')))==46
def build():
    audit_data()
    atlas=fitz.open()
    units=[];toc=[];sections=[]
    old=set(p.stem for p in Path('figures').glob('*.png'))
    assert old.issubset(set(t for _,items in groups for t,_ in items))
    for group,items in groups:
        toc.append([1,group,len(units)+1])
        cards=[]
        for stem,title in items:
            i=len(units)+1
            p=root/'pdf'/(stem+'.pdf')
            png=root/'figures'/(stem+'.png')
            svg=root/'svg'/(stem+'.svg')
            with Image.open(png) as im:
                w,h=im.size
                assert im.info['dpi'][0]>=349 and min(w,h)>600
                im.verify()
            vector=ET.parse(svg)
            texts=vector.findall('.//{http://www.w3.org/2000/svg}text')
            assert texts and all('SimSun' in t.attrib.get('style','') for t in texts)
            with fitz.open(p) as file:
                assert len(file)==1
                page=file[0]
                fonts={f[3].split('+')[-1] for f in page.get_fonts()}
                assert fonts=={'SimSun'},(p,fonts)
                assert all(file.extract_font(f[0])[3] for f in page.get_fonts())
                txt=page.get_text()
                assert not re.search(r'qtp\s*[_-]?\s*v\s*2',txt,re.I) and '�' not in txt
                atlas.insert_pdf(file)
            toc.append([2,f'{i:02d}  {title}',i])
            links=[('PDF',p),('PNG',png),('SVG',svg)]
            xml=root/(stem+'.drawio')
            if xml.exists():
                cells=ET.parse(xml).findall('.//mxCell')
                assert all('fontFamily=SimSun' in c.get('style','') for c in cells if c.get('value'))
                links.append(('draw.io',xml))
            units.append(dict(page=i,section=group,caption=title,name=stem,width=w,height=h,dpi=350,font='SimSun',source=xml.name if xml.exists() else '',pdf_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
            hrefs=''.join(f'<a href="{f.relative_to(root).as_posix()}">{l}</a>' for l,f in links)
            cards.append(f'<article><a href="figures/{png.name}"><img loading="lazy" src="figures/{png.name}" alt="{title}"></a><h3>{i:02d}　{title}</h3>{hrefs}</article>')
        sections.append('<h2>'+group+'</h2><section>'+''.join(cards)+'</section>')
    atlas.set_toc(toc)
    atlas.set_metadata({'title':'轨迹预测、接触风险与可规避性研究图集'})
    file=root/'QTP_论文图集.pdf'
    atlas.save(file,garbage=4,deflate=True)
    atlas.close()
    with fitz.open(file) as doc:
        assert len(doc)==36 and len(doc.get_toc())==42
        for i,page in enumerate(doc):
            if i%12==0:sheet=Image.new('RGB',(1530,1200),'#f0f0f0')
            scale=min(504/page.rect.width,294/page.rect.height)
            pix=page.get_pixmap(matrix=fitz.Matrix(scale,scale))
            im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            sheet.paste(im,(i%3*510,i%12//3*300))
            if i%12==11:sheet.save(root/f'check{i//12}.png')
    pd.DataFrame(units).to_csv(root/'图件索引.csv',encoding='utf-8-sig',index=False)
    (root/'index.html').write_text("""<!doctype html><html lang="zh"><meta charset="utf-8"><title>轨迹预测、接触风险与可规避性研究图集</title>
<style>body{font:17px/1.6 SimSun,serif;margin:3vw auto;max-width:1400px;padding:0 3vw;color:#222}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(395px,100%),1fr));gap:2em}article{border-bottom:1px solid #bbc6ca;padding-bottom:1em}img{width:100%;height:245px;object-fit:contain}h2{margin:2em 0 1em;padding-bottom:.3em;border-bottom:2px solid #174569}h3{font-size:17px;margin:.3em 0}a{margin-right:1em;color:#174569}a:hover{color:#9c382c}</style>
<h1>轨迹预测、接触风险与可规避性研究图集</h1>
<a href="QTP_论文图集.pdf">完整图集</a><a href="README.md">实验说明</a><a href="图件索引.csv">图件索引</a><a href="tables/prediction.csv">预测结果</a><a href="tables/risk.csv">风险结果</a><a href="tables/recording_bootstrap.csv">置信区间</a>
<p>点击图片查看原图。PDF 内嵌宋体，SVG 和 draw.io 需本机安装 SimSun。风险实验使用冲突代理标签。</p>"""+''.join(sections)+'</html>',encoding='utf8')
    print(len(units),'pages;',len(old),'original figures covered')
def archive():
    path=root/'QTP_论文图件.zip'
    files=[root/x for x in ('QTP_论文图集.pdf','图件索引.csv','index.html','README.md','unknown.json')]
    for sub in ['figures','svg','pdf','tables']:files+=list((root/sub).glob('*.*'))
    files+=list(root.glob('*.drawio'))
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f in files:z.write(f,f.relative_to(root).as_posix())
        for f in Path('runs').glob('journal_*.py'):z.write(f,f.as_posix())
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        print('archive OK',len(z.namelist()),'entries',path.stat().st_size)
if __name__=='__main__':
    build()
    if '--check' not in sys.argv:archive()
