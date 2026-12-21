from cinema13 import *
from xml.etree.ElementTree import Element,SubElement as el,ElementTree
import base64,io
D=Path(__file__).resolve().parent/'figures'
def savefig(f,name):
    for ext in ('svg','pdf','png'):f.savefig(D/(name+'.'+ext),dpi=360)
    plt.close(f)
def framework():
    # Single coordinate model for the print illustration and the editable diagrams.net drawing.
    H=596
    f=plt.figure(figsize=(width,width*H/1000))
    a=f.add_axes([0,0,1,1],xlim=(0,1000),ylim=(H,0));a.axis('off')
    root=Element('mxfile',host='app.diagrams.net'); page=el(root,'diagram',name='PAIRF')
    model=el(page,'mxGraphModel',pageWidth='1000',pageHeight=str(H))
    cells=el(model,'root');el(cells,'mxCell',id='0');el(cells,'mxCell',id='1',parent='0')
    def cell(style,val='',edge=False):
        return el(cells,'mxCell',id=str(len(cells)),parent='1',value=val,style=style,**{'edge' if edge else 'vertex':'1'})
    def geom(o,x,y,w,h):
        return el(o,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'})
    def text(x,y,t,sz=16,co=ink,h='center',bold=False):
        a.text(x,y,t,color=co,va='center',ha=h,size=sz*.497,linespacing=1.16,path_effects=[pe.withStroke(linewidth=.23,foreground=co)] if bold else [],zorder=6)
        tw=max((sum(.55 if ord(s)<128 else 1 for s in p) for p in t.splitlines()))*sz+9
        ht=(sz*1.2)*len(t.splitlines())+3
        geom(cell(f'text;html=0;strokeColor=none;fillColor=none;align={h};verticalAlign=middle;fontFamily=SimSun;fontSize={sz};fontColor={co};fontStyle={int(bold)};',t),x-(tw/2 if h=='center' else 0),y-ht/2,tw,ht)
    def region(x,y,w,h,fill,stroke='none',dash=False):
        a.add_patch(Rectangle((x,y),w,h,fc=fill,ec=stroke,lw=.58,ls=(0,(4,2.5)) if dash else '-',zorder=1))
        geom(cell(f'rounded=0;fillColor={fill};strokeColor={stroke};dashed={int(dash)};'),x,y,w,h)
    def box(x,y,w,h,t,co='#fffdfa',stroke='#435668',sz=16):
        region(x,y,w,h,co,stroke);text(x+w/2,y+h/2,t,sz)
    def line(*p,end=True,col=ink,dash=False):
        a.plot(*zip(*p),lw=.82,color=col,ls=(0,(4,2)) if dash else '-',zorder=4)
        if end:a.annotate('',p[-1],p[-2],arrowprops=dict(arrowstyle='-|>',color=col,lw=.88,shrinkA=0,shrinkB=0,mutation_scale=6.5))
        obj=cell(f'endArrow={"block" if end else "none"};strokeColor={col};strokeWidth=1.6;dashed={int(dash)};',edge=True)
        g=el(obj,'mxGeometry',relative='1',**{'as':'geometry'})
        for (xx,yy),typ in zip([p[0],p[-1]],['sourcePoint','targetPoint']):el(g,'mxPoint',x=str(xx),y=str(yy),**{'as':typ})
        if len(p)>2:
            pts=el(g,'Array',**{'as':'points'})
            for x,y in p[1:-1]:el(pts,'mxPoint',x=str(x),y=str(y))
    def img(x,y,w,h,kind):
        fig=plt.figure(figsize=(w/55,h/55),dpi=150)
        ax=fig.add_axes([0,0,1,1])
        clip.map(ax,42,9,'print',heat=kind)
        stream=io.BytesIO();fig.savefig(stream,format='png');plt.close(fig);stream.seek(0)
        a.imshow(plt.imread(stream),extent=(x,x+w,y+h,y),zorder=3,aspect='auto')
        geom(cell('shape=image;aspect=fixed;image=data:image/png,'+base64.b64encode(stream.getvalue()).decode()+';'),x,y,w,h)
    clip=Clip('round')
    sky,sea,sand,rose='#c8e1fa','#c4ebdc','#ffe1a2','#fad1c7'
    for x,y,w,h,c,co,t in [(2,2,323,233,'#edf6fc','#335c85','(a)  逐车观测与道路采样'),(340,2,658,233,'#f1f7f4','#236452','(b)  道路条件多模态预测网络  MapQTP'),(2,257,996,147,'#fff7e8','#8a5517','(c)  动作条件风险场与同源样本比较'),(2,426,609,147,'#f1f3fb','#354c80','(d)  固定预测回放  /  分级与逐车分解'),(627,426,371,147,'#fdf2ef','#97432f','(e)  响应式闭环  /  抑制风险转移')]:
        region(x,y,w,h,c,co,True);text(x+12,y+18,t,18,co,'left',True)
    img(13,40,112,84,False)
    box(139,40,173,84,'20 帧运动历史\n加速度、车身与域\n最近四车相对状态',sky,sz=15)
    line((125,81),(139,81));text(69,141,'原始帧 21187',15)
    from road_data import surface,features
    row=clip.t[1,42]
    m=features(np.tile(row,(1,20,1)),np.ones((1,20),bool),np.zeros((1,4,7)),'rounD',surface('rounD',21))[1].reshape(8,15)
    for i in range(15):
        for j in range(8):
            ok=m[7-j,i]
            region(16+7*i,159+7.8*j,5.65,6.45,'#378779' if ok else '#c6d3dc')
    box(139,155,173,67,'8 × 15 道路指示量\n沿目标纵轴展开',sea,sz=15)
    line((121,189),(139,189))
    line((312,81),(440,81));text(375,65,'151 维')
    line((312,189),(360,189))
    box(360,161,95,56,'96 SiLU\n48 tanh',sea)
    line((455,189),(465,189),(465,111))
    box(440,55,50,56,'拼接\n199',sand)
    line((490,82),(521,82))
    for x,h,sz in [(522,80,256),(570,80,256),(618,60,160)]:
        region(x+6,82-h/2-5,28,h,'#6e9abf','#264d6b')
        region(x,82-h/2,28,h,'#acd9f4','#264d6b')
        for j in range(1,h//10):region(x+2,82-h/2+j*10,24,.8,'#739cbd')
        text(x+14,137,str(sz),15)
        if x<600:line((x+34,82),(x+48,82))
    text(577,164,'三层全连接',16);text(577,186,'逐层 SiLU',16)
    line((652,82),(676,82));box(676,54,48,56,'线性\n89',sand)
    line((724,82),(740,82),(740,60),(756,60));line((740,82),(740,126),(756,126));line((740,126),(740,192),(756,192))
    for j,(t,c) in enumerate([('48  轨迹残差系数\n初速＋趋势＋八组偏置',sky),('32  纵横向尺度参数\n时变半宽与协方差',sea),('8＋1  候选与失配得分\n权重标定与道路筛查',rose)]):
        box(756,34+66*j,216,52,t,c)
        line((972,60+j*66),(986,60+j*66),end=False)
    line((986,60),(986,226),(869,226),(869,267),(802,267),(802,294))
    box(678,294,167,92,'八模态＋匀速失配\n每条共用 256 组扰动\n插值至 75 个时刻',sky,sz=15)
    img(860,294,124,93,True)
    box(454,294,193,37,'邻车样本 × 自车路径',sand)
    box(454,349,193,37,'回放 20 机动、两延迟','#ffffff')
    line((678,312),(647,312));line((550,349),(550,331))
    box(227,294,194,37,'首次相交  /  逐车计权',rose)
    box(227,349,194,37,'接近程度  /  时间加权',sea)
    line((454,312),(421,312));line((438,312),(438,367),(421,367))
    box(15,294,179,37,'接触与缓冲综合分值',rose,sz=15)
    box(15,349,179,37,'风险场暴露值 E',sea)
    line((227,312),(194,312));line((227,367),(194,367))
    text(923,280,'直行暴露值 E',15)
    line((15,312),(9,312),(9,415),(135,415),(135,426))
    line((325,331),(325,340),(430,340),(430,415),(383,415),(383,426))
    line((986,225),(993,225),(993,414),(916,414),(916,426),col='#97432f',dash=True)
    box(15,465,165,42,'两级动作集分别求解',sky,sz=15)
    box(15,521,165,39,'四级可规避相态',sky)
    line((97,507),(97,521))
    box(205,465,198,42,'同一邻车样本比较',sand)
    box(205,521,198,39,'新增与消除接触权重',sand)
    line((304,507),(304,521))
    box(429,465,168,95,'限定达标层级\n比较风险、逐车新增\n与机动代价',sea,sz=15)
    line((180,539),(193,539),(193,513),(415,513),(415,490),(429,490))
    line((403,540),(429,540))
    box(641,465,165,42,'同一假设下推演响应',sky,sz=15)
    box(641,521,165,39,'筛选可变邻车对',rose,sz=15)

    box(830,465,154,42,'自车安全筛选',sand,sz=15)
    box(830,521,154,39,'按 N 与 P 重选',sea)
    line((806,486),(830,486));line((907,507),(907,514),(724,514),(724,521));line((806,539),(830,539))
    text(813,586,'重选与观测',15,teal)
    line((907,560),(907,585),(860,585),end=False,col='#246e61',dash=True)
    line((763,585),(6,585),(6,82),(13,82),col='#246e61',dash=True)
    savefig(f,'framework21')
    ElementTree(root).write(D/'framework21.drawio',encoding='utf-8',xml_declaration=True)
if __name__=='__main__':framework()

