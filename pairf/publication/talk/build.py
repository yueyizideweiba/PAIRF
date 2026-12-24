from pathlib import Path
import re,zipfile,sys,os,io,copy
from lxml import etree as ET
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR,MSO_AUTO_SIZE
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from PIL import Image
from datetime import datetime
W=Path(__file__).resolve().parent
import os,json,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from xml.sax.saxutils import escape
root=Path(os.environ.get("PAIR_RELEASE",W/"inputs"))
fig=W.parent/'paper'/'figures'
media=W/'media'
paper=(W.parent/'paper'/'integrated.md').read_text()
title=paper.splitlines()[0].removeprefix('# ')

source=Path(os.environ.get("PAIR_PPT_BASE", W/'base.pptx'))
if not source.exists():
    from template import load_template
    source=load_template()
p=Presentation(source)
assert len(p.slides)==27
front,end=p.slides[0],p.slides[-1]
front.shapes[4].text_frame.paragraphs[1].runs[0].text=title
INK='090909';RED='DE181B';BLUE='203E53';GRAY='595959';align={'l':PP_ALIGN.LEFT,'c':PP_ALIGN.CENTER,'r':PP_ALIGN.RIGHT}
def rtxt(para,t,size,c=INK,bold=False):
 rr=para.add_run();rr.text=t
 f=rr.font;f.name='Times New Roman';f.size=Pt(size);f.bold=bold;f.italic=False;f.color.rgb=RGBColor.from_string(c)
 pr=rr._r.get_or_add_rPr()
 pr.set('lang','zh-CN');pr.set('altLang','en-US');pr.set('spc','0')
 for tag,font in [('a:ea','微软雅黑'),('a:cs','Times New Roman')]:
  a=OxmlElement(tag);a.set('typeface',font);pr.append(a)
 return rr
def rich(para,t,size,c=INK,bold=False):
 for x in re.split(r'(\*[^*]+\*|\^[^^]+\^)',t):
  if not x:continue
  emph=x[0]in'*^'
  rtxt(para,x[1:-1] if emph else x,size,RED if x[0]=='*' else c,bold or x[0]=='^')
def frame(tf,t,size=18,c=INK,b=False,a='l',line=None,anc='middle',pad=0,wrap=False):
 tf.clear();tf.auto_size=MSO_AUTO_SIZE.NONE;tf.word_wrap=wrap
 tf.vertical_anchor=MSO_ANCHOR.MIDDLE if anc=='middle' else MSO_ANCHOR.TOP
 tf.margin_bottom=tf.margin_top=Pt(0);tf.margin_left=tf.margin_right=Pt(pad)
 for j,x in enumerate(t.split('\n')):
  para=tf.paragraphs[0] if j==0 else tf.add_paragraph()
  para.alignment=align[a];para.line_spacing=Pt(line or size*1.5);para.space_after=para.space_before=Pt(0)
  rich(para,x,size,c,b)
def txt(x,y,w,h,t,size=18,c=INK,b=False,a='l',line=None,anc='middle',pad=0,wrap=False,name=None):
 obj=S.shapes.add_textbox(Pt(x),Pt(y),Pt(w),Pt(h))
 obj.name=name or re.sub(r'[\*\^\n]','',t)[:28]
 frame(obj.text_frame,t,size,c,b,a,line,anc,pad,wrap)
 return obj
def section(x,y,w,t):return txt(x,y,w,30,t,19,BLUE,True)
def body(x,y,w,t,size=18,lh=29):
 return txt(x,y,w,lh*(t.count('\n')+1),t,size,line=lh)
def cap(t,y=487,h=33,size=15):
 return txt(27,y,906,h,t,size,INK,True,'c',size*1.44)
def pic(fn,x,y,w,h,desc,crop=None):
 if not isinstance(fn,Path):fn=fig/(fn+'.png')
 with Image.open(fn)as im:iw,ih=im.size
 l,t,r,b=crop or (0,0,1,1)
 ratio=iw*(r-l)/(ih*(b-t));dw=min(w,h*ratio);dh=dw/ratio
 obj=S.shapes.add_picture(str(fn),Pt(x+(w-dw)/2),Pt(y+(h-dh)/2),Pt(dw),Pt(dh))
 if crop:obj.crop_left=l;obj.crop_right=1-r;obj.crop_top=t;obj.crop_bottom=1-b
 obj.name=desc;obj._element.xpath('.//p:cNvPr')[0].set('descr',desc)
 return obj
def table(x,y,widths,rh,rows,sz=16,highlight=(),left=False):
 n=len(rows);m=len(widths)
 heights=rh if isinstance(rh,list) else [rh]*n
 assert len(heights)==n
 sh=S.shapes.add_table(n,m,Pt(x),Pt(y),Pt(sum(widths)),Pt(sum(heights)))
 sh.name=rows[0][0]+'对照表';ta=sh.table;ta.first_row=False;ta.horz_banding=False;ta.vert_banding=False
 for j,u in enumerate(widths):ta.columns[j].width=Pt(u)
 for i,vals in enumerate(rows):
  ta.rows[i].height=Pt(heights[i]);assert len(vals)==m
  for j,v in enumerate(vals):
   cell=ta.cell(i,j);cell.margin_left=cell.margin_right=Pt(2);cell.margin_top=cell.margin_bottom=Pt(0)
   cell.vertical_anchor=MSO_ANCHOR.MIDDLE
   frame(cell.text_frame,v,sz,INK,i==0 or i in highlight,'l' if left and j==0 else 'c',sz*1.18,pad=2)
   pr=cell._tc.get_or_add_tcPr()
   for child in list(pr):pr.remove(child)
   for side in ['L','R','T','B']:
    z=OxmlElement('a:ln'+side)
    if side=='T' and i in (0,1) or side=='B' and i in [0,n-1]:
     z.set('w',str(int(Pt(1.28 if (i==0 and side=='T')or i==n-1 else .86))))
     a=OxmlElement('a:solidFill');cc=OxmlElement('a:srgbClr');cc.set('val','191919');a.append(cc);z.append(a)
     a=OxmlElement('a:prstDash');a.set('val','solid');z.append(a)
    else:z.append(OxmlElement('a:noFill'))
    pr.append(z)
   pr.append(OxmlElement('a:noFill'))
 return sh
def note(x,y,w,t,bodytext,size=18,lh=29):
 section(x,y,w,t);body(x,y+34,w,bodytext,size,lh)
def remove(sh):
    tag=sh._element
    rels=tag.xpath('.//a:blip/@r:embed')
    tag.getparent().remove(tag)
    for rel in rels: S.part.drop_rel(rel)
def subtitle(s,title):
    x=s.shapes[2];p=x.text_frame.paragraphs[0]; p.runs[0].text=title
    for r in list(p.runs)[1:]:p._p.remove(r._r)
    x.name=title; s._element.cSld.set('name',title)
def edit(k,title=None,keep=(),section4=False):
    global S
    S=p.slides[k-1]
    if title is not None:subtitle(S,title)
    if section4:
        S.shapes[0].text_frame.paragraphs[0].runs[0].text='4  实验与分析'
        S.shapes[1].width=Pt(190)
    for i,obj in enumerate(list(S.shapes)):
        if i<3 or i in keep:continue
        remove(obj)
    return S
def draw(key,desc,x,y,w,h):
    return pic(media/(key+'.gif'),x,y,w,h,desc)
def formatter(x):
    return f'{x:,}'.replace(',',' ')
def extra(after,ref,title):
    global S
    a=p.slides[ref-1]
    S=p.slides.add_slide(a.slide_layout)
    for obj in list(S.shapes):remove(obj)
    for src in list(a.shapes)[:3]:
        n=copy.deepcopy(src._element)
        S.shapes._spTree.insert_element_before(n,'p:extLst')
    subtitle(S,title)
    ids=p.slides._sldIdLst
    x=ids[-1];ids.remove(x);ids.insert(after,x)
def replace(sh,s,size,lh):
    frame(sh.text_frame,s,size,line=lh)
    sh.name=re.sub(r'[\*\^\n]','',s)[:28]
r=pd.read_csv(media/'ring_transfer.csv')
rr=r[r.horizon_s==3].pivot(index='action_id',columns='neighbor_id',values='cumulative_r')
assert list(rr.index)==[0,13,19]
np.testing.assert_allclose(rr.values,[[.856276,.00092774],[.03592657,.27226939],[.0059472,.00239665]],atol=1e-6)
# Background and method
edit(2,'多车交互中的避撞与风险转移')
body(35,98,900,'环岛入口，黄车 556 前有货车 555，右后方有来车 557。保留邻车实测轨迹，只改变黄车动作，比较三秒内的接触。',16.2,27)
draw('ring_transfer','rounD 21 第 21205 帧。分支共用同一组邻车预测，执行延迟 0.7 s。中图追尾转为侧碰，右图两车均避开。',32,130,896,327)
cap('右转轻刹后，与货车的接触权重从 85.6% 降至 3.6%，与后车却从 0.1% 升至 *27.2%*。左转并加大制动能避开两车。',461,36,14.6)
txt(26,498,908,25,'暖色表示预计两车更接近。横条表示预测中会接触的路径所占权重，红圈标出回放首碰。原记录中三车均未接触。',13.1,GRAY,False,'c')
replace(p.slides[2].shapes[13],'　　风险图能标出危险区域。自车避让时还要判断，哪些机动在路面附着和车道边界内可行，\n采用这些机动后，*原来的冲突能否消除，新的冲突又会落在哪辆车上*。',17.2,29)
edit(4,'2.2   动作条件碰撞风险场（Paired Action-Indexed Risk Field，PAIRF）')
pic('framework21',296,113,636,364,'邻车历史、车道几何、首次接触、车辆能力与风险转移控制')
note(35,114,257,'一　动作条件碰撞风险场','从不同位置出发，分别估计\n保持、制动和转向时的接触\n风险，每种动作对应一幅场。',16.8,26)
note(35,240,257,'二　分级联合机动决策','先判断轻刹或小幅转向能否\n避险，必要时增加制动力或\n扩大转向幅度，允许两者组合。',16.8,26)
note(35,366,257,'三　风险转移辨识与控制','逐车区分消除与新增的接触。\n换道前检查邻道能否容纳自车，\n换道中按后车间距调整制动。',16.8,26)
cap('比较两种自车动作时，固定轨迹回放共用同一条邻车路径，交互闭环则保持邻车的驾驶规则一致。',485,39,15.4)
edit(5,'3.1   结合邻车历史与车道走向的轨迹预测')
pic('road3',322,110,606,336,'上排为 inD 路口，下排为 rounD 环岛。首选轨迹与实测轨迹的距离越近，误差越小。')
note(35,113,282,'车辆交互','网络从目标车周围最多 4 辆\n车的 5 帧运动中提取跟驰、\n接近和减速信息。',16.7,25.5)
note(35,237,285,'车道几何','结合行车区、车道走向和\n宽度预测 8 条候选轨迹，\n再检查各条轨迹是否越界。',16.7,25.5)
note(35,352,284,'路口右转','8 条轨迹原本都越界。加入历史\n和车道走向后，8 条均在路内。',16.7,25.5)
body(36,456,895,'　　首选轨迹指权重最高的预测轨迹。在路口，它与实测轨迹的平均位移误差（ADE）从 1.21 m 降至 *0.37 m*。\n当原有候选都偏离弯道时，单靠剔除越界轨迹，无法找回符合道路走向的转弯路径。',16.4,28)
edit(6,'3.2   逐时峰值与首次接触累计')
body(35,110,897,'　　每一时刻先统计正在接触的路径权重，再取各时刻的最大值，称为*逐时峰值*。首次接触累计按路径统计，\n只要三秒内发生过接触，就把该路径的权重计入一次。多车时假设各车接触独立，以 1 减去未接触权重的乘积。',16.6,29)
txt(25,185,436,30,'三条互斥路径的计算示例',17,BLUE,True,'c')
txt(473,185,468,30,'环岛自车 556 保持运动时的预测',17,BLUE,True,'c')
table(34,231,[67,78,91,91,91],40,[['路径','权重','第 1 秒','第 2 秒','第 3 秒'],['A','30%','接触','接触','分离'],['B','20%','分离','分离','接触'],['C','50%','分离','分离','分离']],15.8)
from pptx.chart.data import XyChartData
from pptx.enum.chart import XL_CHART_TYPE,XL_TICK_MARK,XL_LEGEND_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE
curve=pd.read_csv(media/'aggregation.csv')
assert len(curve)==75 and abs(curve.instant.max()-.7727)<5.e-5 and abs(curve.cumulative.max()-.8572)<5.e-5
data=XyChartData()
for col,lab in [('instant','当时接触权重'),('cumulative','累计接触权重')]:
    sr=data.add_series(lab);sr.add_data_point(0,0)
    for t,v in zip(curve.time_s,curve[col]):sr.add_data_point(float(t),float(v))
gf=S.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS,Pt(482),Pt(213),Pt(442),Pt(202),data)
gf.name='rounD 21，第 21205 帧起的逐时接触权重与累计曲线，步长 0.04 s'
ch=gf.chart;ch.has_title=False;ch.has_legend=True
ch.legend.position=XL_LEGEND_POSITION.TOP;ch.legend.include_in_layout=False
ch.legend.font.name='微软雅黑';ch.legend.font.size=Pt(12.8)
ch.font.name='微软雅黑';ch.font.size=Pt(12.7)
for ax,maximum,step,f in [(ch.category_axis,3,.5,'0.0" s"'),(ch.value_axis,1,.25,'0%')]:
    ax.minimum_scale=0;ax.maximum_scale=maximum;ax.major_unit=step
    ax.major_tick_mark=XL_TICK_MARK.OUTSIDE;ax.minor_tick_mark=XL_TICK_MARK.NONE
    ax.tick_labels.font.name='Times New Roman';ax.tick_labels.font.size=Pt(12.5)
    ax.tick_labels.number_format=f;ax.tick_labels.number_format_is_linked=False
    ax.format.line.color.rgb=RGBColor.from_string('7B7B7B')
ch.value_axis.has_major_gridlines=True;ch.category_axis.has_major_gridlines=False
ch.value_axis.major_gridlines.format.line.color.rgb=RGBColor.from_string('D3D9DF')
ch.value_axis.major_gridlines.format.line.width=Pt(.5)
for sr,col in zip(ch.series,['3D4345','13685D']):
    sr.format.line.color.rgb=RGBColor.from_string(col);sr.format.line.width=Pt(2.1)
    sr.smooth=False
ch.series[0].format.line.dash_style=MSO_LINE_DASH_STYLE.DASH
body(36,428,418,'逐时峰值 30% 只计入路径 A。\n累计还计入 B，合计 *50%*。\n路径 A 连续相交，累计时只计一次。',16.7,27)
body(491,428,430,'第 2 秒，逐时接触权重达到峰值。此前，\n部分路径已与自车分离，此后又有新路径\n与自车相交。累计法能保留两类接触。',16.7,27)
edit(7,'3.3   持续接近与短时接触的区分')
draw('round','真实环岛记录。每帧用五帧邻车编码和局部车道轴向预测，再计算暴露值与接触权重。',312,108,621,383)
note(33,111,268,'风险场暴露值','假设自车从路面上不同位置\n出发，保持当前速度和方向\n行驶三秒。预计两车越近、\n接近时间越长，颜色越暖。',16.5,26.5)
note(33,282,269,'接触权重','只计入预计车身会相交的\n路径。第 21271 帧，货车\n的暴露值较高，接触权重\n仅 0.08%。后车的接触\n权重达到 *1.38%*。',16.5,26.5)
cap('184 帧中有 10 帧，两项指标对前后车的排序相反。暴露值能标出持续接近的区域，仍须逐车检查接触。',491,33,14.9)
edit(8,'3.4   组合机动的道路与附着约束')
body(35,110,900,'　　将 4 档制动与 5 档横向加速度限值组合，得到 *20 种自车机动*。回放中分别延迟 0.7 s 和 1.1 s 执行。\n两档延迟下都要满足整车不越界、单向加速度不超限、制动与转向的合成加速度不超过轮胎附着能力。',16.8,28.5)
section(34,193,414,'摩擦圆筛查')
body(34,228,414,'制动和转向共用轮胎与路面的摩擦力。\n合成加速度的上限为附着系数 μ 乘以\n重力加速度。控制器沿路径分段检查。',17,28)
section(34,335,414,'附着余量')
body(34,370,417,'回放时，控制器将合成加速度占上限的\n比例计入机动代价。比例越小，车辆可供\n后续制动或转向的余量越大。',17,28)
txt(456,188,468,36,'回放中 8 954 个可直行三秒的起点',16.3,BLUE,True,'c')
fr=pd.read_csv(root/'physical_axis/friction.csv').query("group=='primary' and cost=='utilization' and bx==6 and ly==3.5").set_index('mu')
tab=[['附着系数 μ','平均可行动作数','接触起点数']]
for a in [.72,.60,.50,.40]:
    d=fr.loc[a];tab.append([f'{a:.2f}',f'{d.per_origin:.2f}',str(int(d.hit))])
table(460,235,[123,193,146],40,tab,16.2)
cap('当 μ 从 0.72 降至 0.40，原有 90 个指令超限。重选后均满足限值，但可选动作减少，部分冲突难以避开。',482,38,14.7)
# The footage of the sidepass is a kinematic comparison, not an executed choice.
for obj in p.slides[8].shapes:
 if obj.shape_type==13 and obj.image.ext=='gif':
  obj.crop_top=58/780;obj.crop_bottom=52/780
  obj.top+=int(obj.height*58/780);obj.height=int(obj.height*670/780)
subtitle(p.slides[8],'3.5   匝道并行时的转向幅度与侧向间距')
frame(p.slides[8].shapes[8].text_frame,'在图示三种 6 m/s² 制动方案中，\n仅大幅转向使两车始终分离。',15.2,INK,True,'c',22)
edit(10,'3.6   按达标所需的机动强度划分可规避等级')
body(35,111,905,'　　车身擦边通过与相距数米都可能没有接触。为区分两者，将接触权重和进入 0.30 m 缓冲区的权重取平均，\n得到动作分值 F。每种权重都取两档延迟中较大的一项。将 0.05 设为风险预算，分值不超过预算即达标。',16.5,29)
txt(34,184,892,31,'可规避分级与动作选择',17,INK,True,'c')
table(47,225,[166,344,353],40,[['等级','判断依据','控制器的选择'],['安全','保持当前运动即可达标','维持车速和方向'],['预警','轻刹或小幅转向即可达标','在温和机动中选择'],['危险','需要更强的制动或转向','扩大到全部可执行动作'],['集内不可规避','所有可执行动作均未达标','优先保留分值接近最低值的动作']],16.3)
body(36,439,893,'　　温和机动限定制动不超过 2 m/s²、横向加速度限值不超过 1.8 m/s²。若全部动作都未达标，\n保留分值与最低值相差不超过 0.02 的方案。“不可规避”仅指当前候选中没有达标方案。',17.3,29)
# Replace the old coupling example with the matched-event example.
edit(11,'3.7   同一邻车的新增接触与消除接触')
body(35,111,899,'　　给邻车的每条预测路径编号。先看自车保持运动是否接触，再用相同路径检验新的避让动作。\n只比较前后两次的接触权重，会把有些新冲突抵消掉。',17.8,29)
txt(30,184,900,28,'计算示例　同一辆邻车的 10 条等权路径，横线表示未接触',16.8,INK,True,'c')
table(53,224,[144]+[71]*10,39,[['路径编号']+[str(i)for i in range(1,11)],['保持时','接触','接触','接触']+['—']*7,['避让时','—','—','接触','*接触*']+['—']*6,['接触变化','消除','消除','保留','*新增*']+['—']*6],16)
body(38,390,898,'　　总权重从 30% 降到 20%，但第 4 条路径上*新增了 10% 的接触权重*。在同一可规避等级内，\n控制器先按风险分值和机动代价选出参照动作。随后只比较分值不超过参照的候选动作，\n再将逐车新增接触权重纳入代价，重新选择机动。',17.5,30)
edit(12,'3.8   环岛避让中的接触转移与道路约束')
body(35,110,900,'　　开场环岛中，自车保持运动会追上货车 555。右转轻刹虽把分值从 0.919 降至 0.660，\n却转为与后车 557 接触。这里的分值综合了两档延迟和缓冲区，开场动画只展示一档延迟下的接触权重。',16.7,29)
pic('transfer10',35,173,890,279,'固定邻车轨迹，分别保持、右转轻刹、左转重刹。转向以自车视角为准。')
body(35,452,899,'　　另一个候选分值仅为 0.029，却在延迟 0.7 秒时于第 1.76 秒越界。控制器选择*左转并加大制动*，\n分值 0.057 仍略高于 0.05 的预算，但在两档延迟的回放中均避开了两车。预测超出预算不等于必然接触。',16.7,28)
# Use the original comparison layout on the slide about conditional forecasting.
def oldshape(src,j):
    ob=copy.deepcopy(src.shapes[j]._element);em=ob.xpath('.//p:cNvPr')[0]
    em.set('id',str(S.shapes._next_shape_id))
    S.shapes._spTree.insert_element_before(ob,'p:extLst')
    return S.shapes[-1]
edit(13,'3.9   自车机动与邻车响应的闭环推演')
body(35,107,902,'　　闭环仿真中*只控制自车*。对同一个动作，分别推演邻车延迟 0.4、0.6、0.8 秒响应时的接近程度。\n车身相交时接近分值为 1，间隙从略大于零增至 1.25 m 时，分值从 0.5 线性降至 0。',17,28)
note(36,182,422,'换道前　主冲突筛选与间距检查','沿当前车道续行时，接近分值最先超过\n0.05 的邻车称为主冲突对象。排除邻道\n间距不足的方向，优先保留对该车分值\n不超过 0.05 的动作。',16.5,26)
note(496,182,435,'换道中　分车比较、重选制动','锁定目标车道，比较通过能力筛查的各档\n制动。每种响应下，先取每辆邻车在预测\n时域内的最高接近分值，再取各车最大值。\n三种响应的均值与动作代价共同决定制动。',16.5,26)
section(36,336,888,'本车道复核　避免主冲突筛选迫使自车驶入危险邻道')
body(36,371,898,'　　若达标动作都要求换道，且其风险在三种响应下的均值都达到 0.5，则重新纳入本车道内平均风险和\n主冲突分值均低于 0.5 的动作。这样，单独降低前车风险就不会排除所有风险较低的直行方案。',16.6,27)
cap('作为对照，主冲突优先策略在换道中仍优先降低初始冲突对象的分值。若无方案达标，只保留该分值最低的动作。',459,47,15.2)
# Samples and replay
edit(14,'4.1   自然驾驶录像与三组检验样本',section4=True)
def copy_photo(j,k):
    im=p.slides[j-1].shapes[k]
    return S.shapes.add_picture(io.BytesIO(im.image.blob),im.left,im.top,im.width,im.height)
obs=copy_photo(15,3);obs.left=Pt(32);obs.top=Pt(149);obs.width=Pt(526);obs.height=Pt(234.9);obs.name='四类道路的实测轨迹，示例仅用于展示道路形态'
txt(28,109,535,33,'实测轨迹和道路类型',18,BLUE,True,'c')
txt(32,392,526,29,'图中为道路示例，样本分组按录像和地点划分。',14.4,GRAY,False,'c')
note(582,110,350,'主样本　13 125 个起点','从 46 段录像选取 168 个交互窗口，\n用于分析交互密集时的避让决策。',16.6,26)
note(582,223,347,'异地样本　1 873 个起点','来自训练、验证和标定均未用过的\n7 个地点，共 16 段录像，检验模型\n在陌生路段上的表现。',16.6,26)
note(582,356,350,'追加样本　1 759 个起点','另取 16 段录像，来自 1 个新路口\n和异地样本中 5 处匝道的其他时段。',16.6,26)
body(36,460,900,'　　一个起点由一辆自车和一个观测时刻确定。只保留邻车在此后三秒持续可见的起点，便于判定接触。\n比较避撞动作时，还要排除自车沿原方向继续行驶便会越界的起点。',17,28)
edit(15,'4.2   邻车观测时长与车道轴向对轨迹预测的影响')
body(34,106,900,'越界率为筛查前首选轨迹的车身中心连线越出行车区的样本占比。筛查后，计算首选轨迹的位置误差。\n平均位移误差（ADE）取 15 个时刻的预测误差均值，终点位移误差（FDE）取第 3 秒末的误差。',16.4,26)
tab2=re.search(r'\*\*表 2　[^\n]+\n\n((?:\|[^\n]+\n?)+)',paper)[1]
rows2=[a.strip('|').split('|')for a in tab2.splitlines()if ':---' not in a]
rows2[0]=['网络配置','参数量（万）']+['越界率（%）','ADE (m)','FDE (m)']*2
txt(333,165,298,28,'主样本',16,BLUE,True,'c')
txt(632,165,298,28,'异地样本',16,BLUE,True,'c')
table(30,195,[194,108,106,96,96,106,96,96],30,rows2,15.0,(6,),True)
body(34,414,900,'　　后四种配置的参数量相同。异地样本中，把单帧改为五帧，未输入车道轴向时，FDE 缩小 12 mm，\n输入车道轴向后缩小 *43 mm*。主样本也呈现同一趋势。',16.6,27)
cap('车道轴向约束可能的行驶方向，连续观测则有助于判断车辆沿该方向加速还是让行。',477,39,15.6)
edit(16,'4.3   保持运动时的接触风险排序')
body(35,111,900,'　　按风险从高到低排列起点，再用实测邻车轨迹检查自车直行三秒内是否接触。接触起点越集中在前列，\n平均精度（AP）就越高。三组中实际发生回放接触的起点分别有 621、96 和 139 个。',16.9,28)
txt(31,184,521,32,'相同轨迹预测下的平均精度（AP）',16.8,BLUE,True,'c')
ranks=pd.read_csv(root/'predict/table3.csv').set_index('group').loc[['primary','site','extra']]
tab=[['来源','风险分值','主样本','异地样本','追加样本']]
for g,k,label in [('积分参照','glr','接触强度积分'),('积分参照','stable','多边形重叠峰值'),('同组路径','peak','逐时峰值'),('同组路径','w','首次接触累计')]:
    tab.append([g,label]+[f'{x:.4f}' for x in ranks[k].tolist()])
table(35,229,[88,142,88,98,98],37,tab,15.1)
note(574,182,358,'两种文献积分方法','Weiss 等对接触强度作时间积分。\n用 Kaufeld 等的程序逐时计算车身\n重叠的概率，再取三秒内的最大值。',16.4,25.5)
note(574,315,360,'时间汇总与排序','后两行使用同一组路径。累计法能\n计入不同时间发生的接触，也会抬高\n部分未接触起点的分值，使它们排在\n真实接触起点之前。',16.3,25.5)
cap('首次接触记录保留了涉事车辆和路径编号，可追踪避让前后消除与新增的接触。',465,45,16.2)
edit(17,'4.4   联合机动对避撞效果的影响')
def source_table(i):
 text = paper if i not in (5,7) else (W.parent/'supplement.md').read_text()
 i={5:'S1',6:5,7:'S2',8:6,9:7}.get(i,i)
 st=re.findall(r'\*\*表 '+str(i)+r'　[^\n]+\n\n((?:\|[^\n]+\n?)+)',text)[0]
 return [l.strip('|').split('|') for l in st.strip().splitlines() if ':---' not in l]
def grouped(i,x,y,widths,rh,headers,sz,hi):
 data=source_table(i)
 labels=[q.split(' ',1)[1] for q in data[0][1:]]
 top=[data[0][0]]
 for t,count in headers:top += [t]+['']*(count-1)
 rows=[top,['']+labels]+data[1:]
 t=table(x,y,widths,rh,rows,sz,(1,hi),True).table
 def combine(i,j,k,l,title):
  c=t.cell(i,j);c.merge(t.cell(k,l));frame(c.text_frame,title,sz,BLUE,True,'c',sz*1.22)
 combine(0,0,1,0,top[0])
 j=1
 for title,count in headers:
  combine(0,j,0,j+count-1,title);j+=count
 for c in t.rows[1].cells:
  pr=c._tc.get_or_add_tcPr()
  for oo in list(pr):
   if oo.tag==qn('a:lnB'):pr.remove(oo)
  line=OxmlElement('a:lnB');line.set('w',str(int(Pt(.8))))
  a=OxmlElement('a:solidFill');cc=OxmlElement('a:srgbClr');cc.set('val','191919');a.append(cc);line.append(a);pr.insert(0,line)
body(34,105,900,'固定邻车的实测轨迹，只改变自车的可选机动。三组分别有 8 954、1 134 和 1 153 个道路可行起点。\n任一执行延迟下相交即记接触，选择保持运动以外的动作即记干预。',16.3,26)
grouped(4,31,168,[218]+[113]*6,25,[('接触起点数（个）',3),('干预起点数（个）',3)],14.2,8)
body(36,427,891,'主样本中仅制动的接触更少，异地样本中仅转向更好。按场景选择制动或转向，已获得大部分收益。\n允许同时制动与转向后，接触数继续下降，但相对二者择一的配对 95% 置信区间均包含零。',16.1,25)
cap('只靠一种固定的避让方式，难以适应不同路段的通行空间。',483,33,16)
S=p.slides[17]
subtitle(S,'4.5   仿真事故片段中的接触消除与新增')
replace(S.shapes[3],'　　DeepAccident 仿真事故片段中有 107 个直行自车样本，其中 46 个出现接触。接管直行自车后，\n比较最大可行直线制动与联合机动。邻车沿原记录行驶。按自车样本逐一核对接管前后是否发生接触。',17,28)
frame(S.shapes[4].text_frame,'接触状态发生变化的自车样本数',16.3,INK,True,'c',24)
replace(S.shapes[8],'　　汇入案例中，自车减速即可与汇入车错开。最大可行制动在事故片段中消除了更多原有接触，\n但也使原先没有接触的自车卷入冲突。联合机动在这些事故片段中未引入新的自车接触。\n*判断接管是否合适，需要逐车核对避开了哪些事故，又新增了哪些接触。*',16.8,27)
edit(19,'4.6   路口先行决策与首碰对象变化')
body(35,106,900,'四车路口按道路交角分为 A、B、C 三组，每组 8 192 个初态。后车可主动避让横穿车。\n若第一对接触车辆中有自车，记为自车首碰，否则记为邻车首碰。每个初态只统计首次接触。',16.8,27)
grouped(6,33,184,[191]+[117]*6,32,[('A 组（82°、98°）',2),('B 组（77°、103°）',2),('C 组（72°、108°）',2)],15.2,6)
body(36,425,894,'停车筛查要求自车能停在交点前，并给后车留下制动距离。若自车先行，后车也可能提前加速。\n限制新增风险后，自车首碰少于停车筛查，邻车首碰少于不设上限的先行策略。',16.1,25)
cap('原先较早的自车接触消失后，已有的邻车冲突也可能成为首碰。首碰对象改变不一定意味着新增事故。',482,36,14.8)
endhead=[copy.deepcopy(x._element) for x in list(p.slides[25].shapes)[:2]]
def newslide(k,t):
 global S
 S=p.slides[k-1]
 for ob in list(S.shapes):remove(ob)
 for src in list(p.slides[18].shapes)[:3]: S.shapes._spTree.insert_element_before(copy.deepcopy(src._element),'p:extLst')
 subtitle(S,t)
newslide(20,'4.7   六车闭环的控制条件与对照设计')
body(34,105,900,'　　CARLA Town05 含急刹、汇入、横穿和对向左转。按初态随机种子另设 A、B 两组，每组每类 24 例。\n同一初态下，六车的初始位置、初速和背景驾驶规则相同。*自车 E 每 0.25 秒更新一次指令，其他车辆自行跟驰或让行。*',16.2,26)
note(36,177,430,'邻车响应与预测误差','沿已知路线向前推演 4.2 秒。若自车切入，\n后车可以减速，减速时机取决于驾驶人反应。\n在首碰前比较 8 800 个邻车观测。',16.1,26)
table(39,304,[212,190],29,[['行程预测方法','2 秒平均位置误差'],['沿路线外推','1.220 m'],['轨迹网络','1.333 m'],['外推与网络融合','1.104 m'],['融合后计入响应','1.033 m']],15.5,(4,))
note(499,177,425,'策略对照','主冲突优先策略在换道中继续优先避让\n最初的冲突车辆。本文方法在确定换道方向后，\n随前后车间距变化重新选择制动强度。',16.3,26)
note(499,318,423,'排序消融','保持预测、筛查和动作代价相同，仅改变\n排序时计入的车辆。每一可行方向最多可\n比较六档制动，包括不制动。',16.3,26)
cap('下面四组动画均来自六车仿真。数字为仿真时刻，关键帧短暂停留，发生自车接触的一列定格在接触时刻。',470,42,14.7)
newslide(21,'4.8   前车急刹时的换道方向与风险转移')
draw('carla1','CARLA 定向急刹。仅制动、仅按前车排序、多车排序。',18,110,630,357)
note(665,109,276,'同一制动请求','1.50 秒，三者均请求 5.5 m/s²\n制动。X 急刹，左后车 Y 比\n自车 E 快 5.42 m/s。',15.3,23)
table(666,231,[89,85,81],28,[['接近分值','E–X','E–Y'],['仅制动','0.392','0'],['左移','0.103','1.000'],['右移','0.108','0']],14.5,(3,))
body(664,363,282,'左移时，Y 已请求强制动，\n但只剩 0.45 秒就与 E 接触。\n右移给 Y 留出了直行空间。',15.4,24)
cap('左右换道对前车的分值只差 0.005，差别在侧后方。另设的 48 个急刹初态中有 10 个出现这三种结局，单独统计。',465,50,14.4)
tm=[
('4.9   横穿冲突中的本车道复核','横穿车辆 X 减速','2.75 秒，若只保留能避开 X 的达标动作，\n自车 E 必须换道。此时 Y 正从左侧接近。','保留直行制动','取消复核时，E 左移，4.15 秒与 Y 接触。\n复核后，E 留在原车道，请求 1.5 m/s²\n制动，让 Y 先从左侧通过。','左移的多车接近分值为 0.796。\n本车道轻刹的分值为 *0.123*。','两列只改变本车道复核。保留略高于主冲突门限的直行动作，可以避免驶入风险更高的邻道。'),
('4.10   支路汇入时的制动空间与侧后车通行','汇入车辆 X 占用前方道路','2.25 秒，主冲突优先策略选择向右避让。\n右侧来车 Y 仍在接近，E 换道后继续制动，\n两车在 3.85 秒接触。','为右侧来车保留通道','本文方法在本车道请求 3.5 m/s² 制动，\n随后根据间距调整制动力。Y 从右侧通过，\nE 在仿真时段内前进 64.31 m。','两列比较整套策略，换道尺度和\n候选排序规则均有差异。','前车与右侧来车对自车的制动要求不同。留在原车道减速，可把这两条行驶路径分开。'),
('4.11   对向左转冲突中的自车卷入','首碰发生在邻车之间','两列中，左转车 X 和直行车 Y 均在\n3.90 秒接触。自车 E 无法通过此次\n机动阻止两车相撞。','目标车道的间距检查','去掉检查后，E 向左避让，在 4.40 秒\n又与 Y 接触。保留检查时，E 在本车道\n制动，未卷入前方事故。','两列都计入全场接触，只有左列\n计入自车接触。','自车避免卷入与阻止邻车首碰是两个不同的结果。仅统计全场有无接触，会漏掉两列的差别。')]
for j,(title1,t1,b1,t2,b2,b3,c) in enumerate(tm):
 newslide(22+j,title1)
 draw('carla'+str(j+2),'CARLA Town05，'+title1,22,108,506,359)
 note(548,110,393,t1,b1,15.9,24.8)
 note(548,245,393,t2,b2,15.9,24.8)
 body(549,391,388,b3,15.6,24)
 cap(c,469,49,14.7)
newslide(25,'4.12   六车闭环中的自车接触与通行结果')
body(36,107,895,'　　A 组按场景计数比较不同策略，B 组按初态配对检验排序对象的影响。每组 96 例。无接触时，\n以 6.75 秒内沿路线前进 45 m 为通行标准。优先策略指主冲突优先策略，去除的代价为附着占用代价。',16.2,26)
def result(k,hh,hi):
 rows=source_table(k)
 rows[0]=[v.replace('无接触 ','无接触\n')for v in rows[0]]
 widths=[45,208,83,95,95,83,105,88,98]if k==8 else [189,96,109,109,98,110,86,103]
 table(30,172,widths,[40]+[hh]*(len(rows)-1),rows,14.5,hi,False)
result(8,28,(5,7))
body(36,411,896,'从仅按主冲突对象排序改为多车排序，两组的自车接触合计从 *35 例降至 0 例*，无接触通过从 *104 例增至 144 例*。\nB 组对照中的 17 例自车接触有 11 例发生在急刹场景。改用多车排序后，其中 10 例改向另一侧绕行。',16.0,27)
cap('邻车间接触在 A 组少 3 例，在 B 组逐例不变。两组均有更多场景达到无接触通行标准。',477,40,15.1)
newslide(26,'4.13   各决策模块对六车闭环避撞的影响')
body(36,106,899,'　　A 组每种策略均统计 96 例。取消间距检查时，7 例自车接触均发生在邻车首碰之后。取消本车道复核时，\n两例自车接触均为自车与侧后车首碰。前者是随后卷入，后者是换道引入了新的冲突。',16.3,27)
result(9,30,(6,))
body(37,393,897,'分开取峰时，共同风险和新增风险的峰值可能来自不同车辆。PAIRF 直接取各车接近分值的最大值。\n两种方法均无自车接触。与分开取峰相比，PAIRF 的*邻车间接触少 3 例，无接触通过多 8 例*。',16.6,27)
cap('急制动按 0.5 秒平均减速度达到 4 m/s² 计，横向超限按 0.25 秒法向加速度幅值超过 3.5 m/s² 计。首碰后不再计这两项。',468,44,13.9)
S=p.slides[26]
for obj in list(S.shapes):remove(obj)
for src in list(endhead):S.shapes._spTree.insert_element_before(src,'p:extLst')
S._element.cSld.set('name','讨论与结论')
S.shapes[0].text_frame.paragraphs[0].runs[0].text='5  讨论与结论'
exec((W/'conclusion.py').read_text())

extra(19,19,'4.7   公开道路场景中的干预条件')
body(36,109,898,'在 BehaviorBench 中按首帧跟驰关系、交角与到达时差选取 39 段 Waymo 记录。用智能驾驶员模型\n（IDM）和近端策略优化（PPO）控制背景车。不同自车策略在同一批路段上独立运行。',16.5,27)
grouped(7,34,180,[251]+[161]*4,26,[('IDM 背景（39 段）',2),('PPO 背景（39 段）',2)],14.8,8)
body(36,423,900,'后四行在 PPO 候选上外接筛查或重选。仅筛查自车已消除一次接触。9 对接触邻车中，\n6 对在首个 0.1 秒内已相撞，另 3 对在接触前的预测分值不随可行动作改变。',16.1,25)
cap('要干预邻车冲突，既要有足够的反应时间，也要有能改变相关车辆间距的候选动作。',482,35,15.6)
for n in range(20,27):
 sl=p.slides[n]
 subtitle(sl,re.sub(r'^4\.[0-9]+','4.'+str(n-12),sl.shapes[2].text))
front._element.cSld.set('name',title)
p.core_properties.title=title
p.core_properties.subject='多车交互与自动驾驶避撞决策'
p.core_properties.author=os.environ.get('PAIRF_AUTHOR','')
p.core_properties.last_modified_by=''
p.core_properties.comments=''
p.core_properties.modified=datetime.now()
p.core_properties.revision=3
ns=len(p.slides)
sn=''.join('<vt:lpstr>'+escape(x._element.cSld.get('name',''))+'</vt:lpstr>' for x in p.slides)
app=f'<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"><PresentationFormat>宽屏 (16:9)</PresentationFormat><Slides>{ns}</Slides><Notes>0</Notes><HiddenSlides>0</HiddenSlides><HeadingPairs><vt:vector size="2" baseType="variant"><vt:variant><vt:lpstr>幻灯片标题</vt:lpstr></vt:variant><vt:variant><vt:i4>{ns}</vt:i4></vt:variant></vt:vector></HeadingPairs><TitlesOfParts><vt:vector size="{ns}" baseType="lpstr">{sn}</vt:vector></TitlesOfParts></Properties>'
next(part for part in p.part.package.iter_parts() if str(part.partname)=='/docProps/app.xml').blob=app.encode()
media_paths={};pages=[]
for k,sl in enumerate(p.slides,1):
    for x in sl.shapes:
        if x.shape_type==13 and x.image.ext=='gif':
            original=k
            poster={2:media/'ring_transfer.png',7:media/'round.png',**{21+i:media/f'carla{i}.png' for i in range(1,5)}}.get(k)
            if not poster:poster=next((W/'preview').glob(f'{original}.*'))
            media_paths[hashlib.sha256(x.image.blob).digest()]=poster
            pages.append(k)
assert len(media_paths)==8
out=W/'20261226.pptx'
p.save(out)
print('slides',len(p.slides),'gifs',pages)
with zipfile.ZipFile(out) as orig,zipfile.ZipFile(W/'static.pptx','w',compression=zipfile.ZIP_DEFLATED) as z:
 for fi in orig.infolist():
  v=orig.read(fi.filename);fn=fi.filename
  if fn.endswith('.gif'):
   f=media_paths[hashlib.sha256(v).digest()]
   im=Image.open(f);buf=io.BytesIO();im.save(buf,'PNG')
   v=buf.getvalue();fn=fn[:-4]+'_still.png'
  elif fn.startswith('ppt/slides/_rels/')and fn.endswith('.rels'):
   v=v.replace(b'.gif"',b'_still.png"')
  z.writestr(fn,v)
