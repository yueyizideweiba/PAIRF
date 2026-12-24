import os
from pathlib import Path
import numpy as np,pandas as pd,re,xlsxwriter as xl
from scipy.stats import binomtest
from pptx import Presentation
from docx import Document

from xlsxwriter.utility import xl_col_to_name as col
from zipfile import ZipFile
import pymupdf as pdf
import hashlib,io
from PIL import Image
src=Path('paper/integrated.md').read_text()
supplement=Path('supplement.md').read_text()
def tbl(n):
 text=supplement if n in (5,7) else src
 n={5:'S1',6:5,7:'S2',8:6,9:7}.get(n,n)
 return [line.strip('|').split('|')for line in re.search(r'\*\*表 '+str(n)+r'　[^\n]+\n\n((?:\|[^\n]+\n?)+)',text)[1].splitlines() if ':---' not in line]
keys=['contact','done','short','ego','neighbor','strong_brake','lateral']
names={'joint':'主冲突优先','direct':'优先策略改用直接取峰','nocap':'优先策略去除能力约束与代价','no_steer':'仅制动','strict':'取消本车道复核','split':'改用分开取峰','no_primary':'取消主冲突筛选','no_gap':'取消间距检查','lean':'PAIRF','one_responding':'仅按主冲突对象排序'}
a=pd.read_csv('exp/audit/isolation.csv');g=pd.read_csv('exp/guard_review/trials.csv')
idx=['batch','family','scene']
f=lambda df,method:df[df.method==method].set_index(idx).sort_index()
correction=pd.read_csv('analysis/pairf_A.csv')
assert len(correction)==1
arow=correction.iloc[0]
assert arow['group']=='A' and arow.method=='lean' and arow.n==96
A=list(map(int,arow[keys]))
assert sum(A[:3])==96 and A[3]==0 and A[0]==A[4]
assert not (g.method=='lean').any() and not ((a.scope=='all') & (a.method=='lean')).any()
b=pd.concat([g,a[(a.scope=='all')&(a.method!='lean')],a[a.scope=='fresh']]).copy()
b['label']=b.method.map(names)
b['group']=np.where(b.scope=='fresh','B','A')
assert b.label.notna().all() and len(b)==1056 and not b.duplicated(['label']+idx).any()
assert (b[keys[:3]].sum(axis=1)==1).all() and (b[['ego','neighbor']].max(axis=1)==b.contact).all()
assert ((b.contact==0)&(b.distance_m>=45)).astype(int).equals(b.done)
for n in [8,9]:
 for r in tbl(n)[1:]:
  group,name,*vs=r if n==8 else ['A']+r
  sub=b[(b.label==name)&(b.group==group)]
  if group=='A' and name=='PAIRF':
   assert sub.empty and list(map(int,vs))==A
  else:
   assert len(sub)==96 and sub[keys].sum().tolist()==list(map(int,vs)),name
  assert sum(map(int,vs[:3]))==96 and max(map(int,vs[3:5]))<=int(vs[0])<=sum(map(int,vs[3:5]))
for i in [2,8,9]:pd.DataFrame(tbl(i)[1:],columns=tbl(i)[0]).to_csv(f'talk/inputs/published/table{i}.csv',index=False)
comparisons=[]
for scope,df,ref in [('B',a[a.scope=='fresh'],'one_responding')]:
 left=f(df,ref);right=f(df,'lean')
 assert left.index.equals(right.index)
 rng=np.random.default_rng(4102)
 sample=np.hstack([rng.choice(z,(20000,len(z)))for z in left.reset_index().groupby(idx[:2]).indices.values()])
 for metric,label in zip(keys,tbl(8)[0][2:]):
  d=(left[metric]-right[metric]).values
  n1,n2=int((d>0).sum()),int((d<0).sum())
  lo,hi=np.quantile(d[sample].sum(1),[.025,.975]);p=binomtest(n1,n1+n2).pvalue if n1+n2 else 1.
  if metric=='ego':
   print(scope,ref,n1,n2,lo,hi,p);assert n2==0 and (n1,lo,hi) ==(17,11,23)
  if metric=='neighbor':assert not d.any()
  comparisons.append([scope,names[ref],label,int(left[metric].sum()),int(right[metric].sum()),n1,n2,n1-n2,lo,hi,p])
book=xl.Workbook('PAIRF.xlsx',{'strings_to_urls':False});book.set_properties({'author':os.environ.get('PAIRF_AUTHOR',''),'title':src.splitlines()[0][2:]})
def fmt(**kw):return book.add_format(dict(font_name='微软雅黑',font_size=10,valign='vcenter',**kw))
head=fmt(bold=True,bg_color='#22475E',font_color='white',align='center')
val=fmt(align='center');alt=fmt(bg_color='#EFF5F7',align='center');deci=fmt(num_format='0.0000',align='center');pval=fmt(num_format='0.00000000',align='center')
def sheet(title,rows,width=None):
 sh=book.add_worksheet(title);sh.freeze_panes(1,1);sh.hide_gridlines(2);sh.set_default_row(21);sh.set_row(0,29);sh.set_landscape();sh.fit_to_pages(1,0);sh.repeat_rows(0)
 for j in range(len(rows[0])):sh.set_column(j,j,width[j] if width else (27 if j==0 else 18))
 for i,row in enumerate(rows):
  for j,v in enumerate(row):
   if isinstance(v,str)and re.fullmatch(r'-?\d+(\.\d+)?',v):v=float(v)if '.'in v else int(v)
   if pd.isna(v):v=None
   sh.write(i,j,v,head if i==0 else (pval if j==10 and title=='配对分析' else deci) if isinstance(v,float) else (alt if i%2==0 else val))
 if len(rows)>30:sh.autofilter(0,0,len(rows)-1,len(rows[0])-1)
 return sh
sheet('使用说明',[['内容','说明'],['论文与汇报','长稿表 6、表 7 对应汇报第 26、27 页。A 组 PAIRF 取自作者提供的汇总，两表共用同一输入。'],['统计口径','仿真 6.75 s。全场接触、无接触且行程达到 45 m、无接触且不足 45 m 三项互斥。'],['样本','A、B 两组更换初态随机种子，每组 96 个初态，四类各 24 个，均在 Town05。'],['A 组 PAIRF','原始输入见“A组汇总”。表 6 与表 7 引用同一行。两组的计数差见“排序对照”，不作逐例推断。'],['六车逐例','共 1 056 条。A 组含九种对照，B 组含两种排序。A 组 PAIRF 无对应新逐例记录，不列入此页。'],['主冲突优先','完整策略对照，换道时仍优先避开初始对象，另有两种变体。'],['仅按主冲突对象排序','与PAIRF共用筛查与复核，仅改变排序时计入的邻车。'],['配对分析','仅 B 组。差值为对照减本文。按批次和场景类型分层配对重采样 20 000 次，双侧精确检验未校正。'],['首碰与卷入','只要自车涉及任一接触就计入自车接触。邻车间接触可与自车接触重叠。'],['急制动与横向超限','截至全场首碰前，0.5 s 平均减速度达到 4 m/s² 或 0.25 s 法向加速度幅值超过 3.5 m/s²。'],['案例','图 10 出自额外 48 个急刹初态，未并入两组统计。图 11 两例均来自A 组。'],['表 5','四车 A、B、C 组按路口交角划分，与六车试验按初态划分的 A、B 组分别统计。'],['补充 S1 与 S2','事故回放与公开基准的完整对照。短稿表 6 选列主对照，消融改用正文。'],['表 2 至表 5','对应各自独立的样本与指标。表 2 取作者提供的汇总结果，误差单位为 m，越界率按百分数列示。']], [27,112])
def plot(sh,name,count,series,at,kind='column'):
 c=book.add_chart({'type':kind})
 for j,clr in zip(series,['#204C70','#BF6437','#32857E']):
  c.add_series({'name':[sh.get_name(),0,j],'categories':[sh.get_name(),1,0,count,0],'values':[sh.get_name(),1,j,count,j],'fill':{'color':clr},'line':{'color':clr},'data_labels':{'value':True} if kind!='line' else {}})
 c.set_title({'name':name});c.set_size({'width':800,'height':320});c.set_legend({'position':'bottom'});c.set_y_axis({'min':0});sh.insert_chart(at,c)
for n in (8,9):
 rows=tbl(n);offset=int(n==8);sh=sheet(f'表{n-2}',[r+['互斥三项合计'] if not i else r+[96]for i,r in enumerate(rows)],[10]*offset+[34,14,19,19,14,17,14,16,18])
 for i,r in enumerate(rows[1:],1):
  for j in range(1,8):
   if r[offset]=='PAIRF' and (not offset or r[0]=='A'):
    sh.write_formula(i,j+offset,f"='A组汇总'!{col(j)}2",alt if i%2==0 else val,A[j-1])
    continue
   c=col(j+4);v=col(offset)
   grp=f'$A{i+1}' if offset else '"A"'
   sh.write_formula(i,j+offset,f"=SUMIFS('六车逐例'!${c}$2:${c}$1057,'六车逐例'!$B$2:$B$1057,${v}{i+1},'六车逐例'!$A$2:$A$1057,{grp})",alt if i%2==0 else val,int(r[j+offset]))
  sh.write_formula(i,8+offset,f'=SUM({col(1+offset)}{i+1}:{col(3+offset)}{i+1})',val,96)
 if n==9:plot(sh,'A 组各策略的自车接触与邻车间接触场景数',len(rows)-1,[4,5],'A11')
# Single input for both A-group full-policy rows. All other cells sum logged runs.
srcA=sheet('A组汇总',[tbl(9)[0]+['互斥三项合计'],['PAIRF']+A+[96]],[18,15,20,20,15,17,15,16,18])
srcA.write_formula('I2','=SUM(B2:D2)',val,96)
srcA.merge_range('A4:I4','A 组 PAIRF 共 96 例。B2 至 H2 为作者提供的七项汇总计数，表 6 和表 7 同步引用。',val)
srcA.merge_range('A5:I5','全场接触包含自车接触与邻车间接触。核算总例数时只对 B、C、D 三列求和。',val)
srcA.data_validation('B2:H2',{'validate':'integer','criteria':'between','minimum':0,'maximum':96})
srcA.conditional_format('I2',{'type':'cell','criteria':'!=','value':96,'format':fmt(bg_color='#FFE9DF',font_color='#9C2816')})
summary=sheet('排序对照',[['组别','排序对象']+tbl(8)[0][2:]], [12,31,15,19,19,15,16,14,14])
m8=tbl(8)
for i,(l,r) in enumerate([(5,6),(7,8),(0,0)]):
 group=['A','B','合计'][i]
 for k,name in enumerate(['仅按主冲突对象排序','PAIRF','差值（PAIRF 减对照）']):
  row=1+3*i+k
  sty=alt if k==2 else val
  summary.write(row,0,group,sty);summary.write(row,1,name,sty)
  for j in range(2,9):
   c=col(j);pairs=[(5,6),(7,8)] if l==0 else [(l,r)]
   if k<2:
    expr='='+'+'.join(f"'表6'!{c}{v[k]}" for v in pairs)
    num=sum(int(m8[v[k]-1][j]) for v in pairs)
   else:
    expr=f'={c}{row}-{c}{row-1}'
    num=sum(int(m8[y-1][j])-int(m8[x-1][j]) for x,y in pairs)
   summary.write_formula(row,j,expr,sty,num)
summary.merge_range('A12:I12','差值按 PAIRF 减对照计算。正值代表该指标的场景数较多，负值代表较少。合计基于 192 个初态。',val)
summary.merge_range('A13:I13','无接触通过按 6.75 s 内行程达到 45 m 计。计数差不能确定各初态的结局如何变化。',val)
sheet('配对分析',[['组别','参照策略','指标','参照','本文','仅参照','仅本文','参照减本文','95% 下限','95% 上限','双侧 p']]+comparisons,[10,25,20]+[13]*7+[17])
sub=b[['group','label']+idx+keys+['distance_m','pairs','first_s','ego_first','later','sha256']]
sheet('六车逐例',[['组别','策略','初态批号','场景类型','场景编号']+tbl(8)[0][2:]+['前进距离 m','接触车对','首碰 s','自车首碰','后续卷入','日志 SHA256']]+sub.values.tolist(),[10,32,17,16,19]+[17]*12+[83])
for n in range(2,8):
 rows=tbl(n)
 sh=sheet({5:'补充S1_事故回放',6:'表5',7:'补充S2_公开基准'}.get(n,f'表{n}'),rows,[34]+[26]*(len(rows[0])-1))
 if n==2:
  for i,row in enumerate(rows[1:],1):
   for j,v in enumerate(row[1:],1):sh.write_number(i,j,float(v),fmt(align='center',num_format='0.00'if j in [1,2,5]else '0.000'))
  sh.write('A10','表 2 数据来源');sh.merge_range('B10:H10','作者提供的六项配置汇总结果。筛查前统计越界率，筛查后计算 ADE 与 FDE。',val)
  plot(sh,'筛查后首选轨迹平均位移误差（m）',6,[3,6],'A12')
 if n==4:plot(sh,'固定回放的接触起点数',len(rows)-1,[1,2,3],'A12')
cases=pd.read_csv('exp/audit/weak47_decision.csv')
sheet('图10急刹',[['策略','决策 s','目标横移 m','请求制动','E–X','E–Y','E–A','多车分值','代价','新增','接触 s','车对']]+cases.values.tolist())
z=pd.read_csv('talk/media/aggregation.csv');sh=sheet('时间汇总',[['预测时距 s','逐时相交权重','首次接触累计']]+z.iloc[:,:3].values.tolist());plot(sh,'同组路径的两种时间汇总方式',75,[1,2],'E2','line')
z=pd.read_csv('exp/audit/timeline.csv');z=z[z['clip'].astype(int)<=4]
sheet('四段动画时序',[z.columns.tolist()]+z.values.tolist(),[15]*3+[45]+[17]*(len(z.columns)-4))
for frame in (6736,21269):
 df=pd.read_csv(f'spatial/{frame}.csv')
 sheet(f'图7_{frame}',[df.columns.tolist()]+df.values.tolist(),[14,14,19,22,21,20,20])
book.close()
from lxml import etree as etree
def excelcheck(n,rows):
 with ZipFile('PAIRF.xlsx')as z:
  assert not z.testzip()
  ss=[''.join(t.itertext()) for t in etree.fromstring(z.read('xl/sharedStrings.xml'))]
  table=etree.fromstring(z.read(f'xl/worksheets/sheet{n-6}.xml'))
  def value(c):
   v=c.find('{*}v').text
   return ss[int(v)]if c.get('t')=='s'else v
  cells=[[value(c) for c in r.findall('{*}c')]for r in table.findall('.//{*}row')]
  assert [r[:len(rows[0])]for r in cells]==rows and all(r[-1]=='96'for r in cells[1:])

ppt=Presentation('talk/20261226.pptx')
for n in [8,9]:
 rows=tbl(n);pt=next(o.table for o in ppt.slides[n+17].shapes if o.has_table)
 assert [[c.text.replace('\n',' ') for c in r.cells]for r in pt.rows]==rows
 excelcheck(n,rows)
 d=Document('paper/integrated.docx')
 assert len(d.tables)==7 and [[c.text.replace('\n',' ') for c in r.cells] for r in d.tables[n-3].rows]==rows
 if n==8:
  d=Document('paper/compact.docx')
  assert len(d.tables)==6 and [[c.text.replace('\n',' ') for c in r.cells] for r in d.tables[5].rows]==[rows[i] for i in [0,1,4,5,6,7]]
print('Verified full tables 6 and 7, compact table 6, slides 26 and 27')
