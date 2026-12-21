"""Generate a draw.io source and matched print / screen exports from one layout."""
from pathlib import Path
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle
from matplotlib.font_manager import FontProperties
import numpy as np

OUT = Path("runs/qtp_study/figures")
OUT.mkdir(exist_ok=True,parents=True)
W,H = 1800,1080
fig = plt.figure(figsize=(18,10.8))
ax = fig.add_axes([0,0,1,1], xlim=(0,W),ylim=(H,0))
ax.axis("off")
plt.rcParams.update({"pdf.fonttype":42,"svg.fonttype":"none","font.family":"Microsoft YaHei"})
navy,blue,teal,amber,ink,grey,line = "#132D45","#285E9C","#00796F","#A95420","#183348","#486379","#718A9A"
doc=ET.Element("mxfile",host="app.diagrams.net")
page=ET.SubElement(doc,"diagram",id="QTP",name="QTP 运动条件细化")
model=ET.SubElement(page,"mxGraphModel",pageWidth=str(W),pageHeight=str(H),grid="0",page="1")
root=ET.SubElement(model,"root")
ET.SubElement(root,"mxCell",id="0")
ET.SubElement(root,"mxCell",id="1",parent="0")


def vertex(x,y,w,h,style,value=""):
    cell=ET.SubElement(root,"mxCell",id=f"v{len(root)}",parent="1",vertex="1",style=style,value=value)
    ET.SubElement(cell,"mxGeometry",x=str(x),y=str(y),width=str(w),height=str(h),attrib={"as":"geometry"})


def box(x,y,w,h,fill,stroke="none"):
    vertex(x,y,w,h,f"rounded=0;fillColor={fill};strokeColor={stroke};strokeWidth=1.2;")
    ax.add_patch(Rectangle((x,y),w,h,fc=fill,ec=stroke,lw=.9))


def label(x,y,w,text,size=19,color=ink,bold=False,left=False):
    height=size+10
    align="left" if left else "center"
    style=f"text;html=0;strokeColor=none;fillColor=none;align={align};verticalAlign=middle;fontFamily=Microsoft YaHei;fontSize={size};fontStyle={int(bold)};fontColor={color};spacing=0;"
    vertex(x,y-height/2,w,height,style,text)
    fp=Path.home()/".fonts"/("msyh"+("bd" if bold else "")+".ttc")
    if not fp.exists(): fp=Path("C:/Windows/Fonts/msyh"+("bd" if bold else "")+".ttc")
    font=FontProperties(fname=str(fp),size=size*.72)
    ax.text(x if left else x+w/2,y,text,ha=align,va="center",fontproperties=font,color=color,zorder=5)


def path(pts,color=line,arrow=True,weight=2,dash=False):
    style=f"edgeStyle=none;rounded=0;endArrow={'block' if arrow else 'none'};endFill=1;strokeColor={color};strokeWidth={weight};dashed={int(dash)};"
    cell=ET.SubElement(root,"mxCell",id=f"e{len(root)}",edge="1",parent="1",style=style)
    geo=ET.SubElement(cell,"mxGeometry",relative="1",attrib={"as":"geometry"})
    for p,tag in [(pts[0],"sourcePoint"),(pts[-1],"targetPoint")]:
        ET.SubElement(geo,"mxPoint",x=str(p[0]),y=str(p[1]),attrib={"as":tag})
    if len(pts)>2:
        arr=ET.SubElement(geo,"Array",attrib={"as":"points"})
        for x,y in pts[1:-1]:
            ET.SubElement(arr,"mxPoint",x=str(x),y=str(y))
    ax.plot(*zip(*pts),color=color,lw=.72*weight,ls="--" if dash else "-",zorder=2)
    if arrow:
        end=np.array(pts[-1])
        d=end-pts[-2]
        d=d/np.linalg.norm(d)
        side=np.array([-d[1],d[0]])*5
        ax.add_patch(Polygon([end,end-11*d+side,end-11*d-side],color=color,zorder=3))


def block(x,y,w,h,title,lines,c=blue):
    box(x,y,w,h,"#FFFFFF",{"#285E9C":"#ADC6DD","#00796F":"#8AC5BC","#A95420":"#E0B08C"}[c])
    box(x,y,5,h,c)
    label(x+7,y+28,w-12,title,22,c,True)
    for i,s in enumerate(lines):
        label(x+7,y+63+i*29,w-12,s,18,ink)


def section(y,num,title,extra,c):
    label(55,y,54,num,22,c,True,True)
    label(110,y,1000,title,24,c,True,True)
    label(1120,y,630,extra,18,grey)


label(52,45,1300,"运动条件细化的多模态分位数轨迹预测器",36,navy,True,True)
label(1350,46,390,"QTP   /   842,289 个参数",23,navy,True)
box(32,93,1736,248,"#EFF5FB")
section(123,"01","历史轨迹编码与候选生成","冻结 QTP v2   ·   539,875 个参数",blue)
block(55,161,275,151,"交通参与者图",["20 帧历史，最多 16 个节点","节点 14 维，边 8 维","目标车局部坐标系"])
block(374,161,290,151,"共享时序编码",["节点投影至 128 维","3 个因果残差卷积块","膨胀率 1、2、4"])
block(708,161,307,151,"车间交叉注意力",["目标车查询邻车与边特征","4 个注意力头，末帧聚合","融合数据集嵌入，场景 128 维"])
block(1059,161,321,151,"多模态分位数解码",["8 个可学习查询","恒速基线 + 有界位置残差","按坐标排列 5%、50%、95%"])
block(1424,161,320,151,"初始预测",["8 条轨迹 × 15 步 × 2 轴","每轴 3 个分位数","8 个模态分数 + 1 个未知分数"])
for x in (330,664,1015,1380):
    path([(x+1,234),(x+43,234)],blue)
box(32,361,1736,374,"#EAF6F3")
section(390,"02","运动趋势与候选间交互","训练细化器   ·   302,414 个参数",teal)
block(55,428,291,126,"多尺度运动特征",["取前 1、4、8、12、19 帧","运动差分、有效掩码等 33 维"],teal)
block(394,428,323,126,"场景与运动融合",["拼接 128 + 33 维特征","线性层、层归一化、SiLU → 192 维"],teal)
block(765,428,313,126,"五类运动趋势",["稳态、纵向 ±、横向 ±","类别概率加权求和 5 个嵌入"],teal)
block(1126,428,288,126,"候选特征融合",["场景 + 趋势 + 几何编码","8 个 192 维候选向量"],teal)
block(1462,428,282,126,"模态自注意力",["4 头候选间注意力","残差连接与层归一化"],teal)
block(55,589,420,114,"候选几何编码",["初始中位轨迹相对恒速轨迹的米制残差","每条展平为 30 维，投影至 192 维"],teal)
block(532,589,396,114,"未知概率修正",["融合场景向量 → 未知对数几率增量","与已知模态评分分开计算"],teal)
block(1126,589,618,114,"共享解码头   192 → 384 → 8",["每条候选预测 3 个二维控制点、1 个区间缩放量和 1 个评分增量","三次 Bézier 曲线从零位移开始，连续修正未来 15 步"],teal)
for x in (346,717,1078,1414):
    path([(x+1,490),(x+47,490)],teal)
path([(1603,555),(1603,588)],teal)
path([(598,555),(598,588)],teal)
path([(476,660),(501,660),(501,571),(1267,571),(1267,555)],teal)
path([(186,313),(186,344),(42,344),(42,490),(54,490)],blue)
path([(850,313),(850,349),(606,349),(606,427)],blue)
path([(1584,313),(1584,349),(1756,349),(1756,718),(210,718),(210,704)],blue,True,1.8,True)
box(32,756,1736,185,"#F8F3ED")
block(55,784,365,131,"03   轨迹与概率更新",["中位轨迹平移，区间按正数缩放","更新 8 个分数与未知项，统一归一化"],amber)
block(474,784,365,131,"预测输出",["8 条世界坐标轨迹及权重、未知概率","3 秒预测，每步 0.2 秒"],amber)
block(893,784,379,131,"不确定性校准",["区间宽度换算逐步协方差并旋转","按数据集、预测步进行分裂共形校准"],amber)
block(1326,784,418,131,"动作条件风险求解",["固定自车动作，聚合各模态接触风险","结合模态外风险，计算可规避水平"],amber)
for x in (420,839,1272):
    path([(x+1,849),(x+53,849)],amber)
path([(730,704),(730,745),(237,745),(237,783)],teal)
path([(1450,704),(1450,745),(730,745)],teal,False)
box(32,962,1736,94,navy)
label(58,1008,226,"仅训练时使用",23,"#FFFFFF",True,True)
label(303,990,1437,"真实未来轨迹生成运动类别与误差标签。损失由最小 ADE、分位数损失、软排序、排序后悔值、趋势分类和未知项二分类组成。",19,"#FFFFFF",False,True)
label(303,1027,1437,"六项权重依次为 1、1、0.30、0.25、0.15、0.10。验证集按 minADE + 0.25 × Top-1 ADE 选取训练轮次。",19,"#CAF1EB",False,True)
ET.ElementTree(doc).write(OUT/"01_architecture.drawio",encoding="utf-8",xml_declaration=True)
for ext in ("svg","pdf","png"):
    fig.savefig(OUT/f"01_architecture.{ext}",dpi=200)
fig.savefig(OUT/"01_preview.png",dpi=75)
