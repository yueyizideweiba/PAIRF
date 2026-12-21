from journal_maps import *
import xml.etree.ElementTree as ET
import io,base64
ink='#131820'
B=('#d9edfc','#3383b5');G=('#d8f3ea','#349478');R=('#ffe1dd','#d44a3e');S=('#edf0f6','#495971');O=('#fff0cc','#c79033')
def start(h=612,w=1200):
    global fig,ax,W,H,doc,root,imgs
    W,H=w,h;imgs=[]
    fig=plt.figure(figsize=(W/100,H/100));ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0));ax.axis('off')
    doc=ET.Element("mxfile",host="app.diagrams.net")
    page=ET.SubElement(doc,"diagram",name="Fig")
    model=ET.SubElement(page,"mxGraphModel",pageWidth=str(W),pageHeight=str(H),grid="0",page="1")
    root=ET.SubElement(model,"root");ET.SubElement(root,'mxCell',id='0');ET.SubElement(root,'mxCell',id='1',parent='0')
def vert(x,y,w,h,style,value=''):
    v=ET.SubElement(root,'mxCell',id='v'+str(len(root)),vertex='1',parent='1',style=style,value=value)
    ET.SubElement(v,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),attrib={'as':'geometry'})
def txt(x,y,t,n=17,c=ink):
    w=n*(max(map(len,t.split('\n')))+.5)
    h=n*1.32*len(t.split('\n'))
    ax.text(x,y,t,ha='center',va='center',fontsize=n*.72,c=c,linespacing=1.12,zorder=6)
    vert(x-w/2,y-h/2,w,h,f'text;html=0;strokeColor=none;fillColor=none;align=center;verticalAlign=middle;fontFamily=SimSun;fontSize={n};fontColor={c};spacing=0;',t)
def box(x,y,w,h,t='',col=S,n=17,r=7,lw=1.25):
    fc,ec=col
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=fc,ec=ec,lw=lw,zorder=1))
    vert(x,y,w,h,f'rounded=1;arcSize={r*100/min(w,h)};fillColor={fc};strokeColor={ec};strokeWidth={lw/.72};')
    if t:txt(x+w/2,y+h/2,t,n)
def panel(x,y,w,h,t):
    box(x,y,w,h,'',('#ffffff','#bac1c5'),r=12,lw=1.6)
    txt(x+w/2,y+h-20,t,19)
def path(*pts,c=ink,dash=False,arr=True,lw=1.35):
    style=f"edgeStyle=none;rounded=0;endArrow={'block' if arr else 'none'};endFill=1;strokeColor={c};strokeWidth={lw/.72};dashed={int(dash)};"
    cell=ET.SubElement(root,"mxCell",id=f"e{len(root)}",edge="1",parent="1",style=style)
    geo=ET.SubElement(cell,"mxGeometry",relative="1",attrib={"as":"geometry"})
    for p,tag in [(pts[0],"sourcePoint"),(pts[-1],"targetPoint")]:
        ET.SubElement(geo,"mxPoint",x=str(p[0]),y=str(p[1]),attrib={"as":tag})
    if len(pts)>2:
        a=ET.SubElement(geo,'Array',attrib={'as':'points'})
        for x,y in pts[1:-1]:ET.SubElement(a,'mxPoint',x=str(x),y=str(y))
    ax.plot(*zip(*pts),color=c,lw=lw,ls='--' if dash else '-',zorder=2,solid_capstyle='butt')
    if arr:
        v=np.array(pts[-1]);d=v-pts[-2];d=d/np.linalg.norm(d)
        side=np.array([-d[1],d[0]])*4.2
        ax.add_patch(Polygon([v,v-8*d+side,v-8*d-side],color=c,zorder=3))
def go(x,u,y,**kw):path((x,y),(u,y),**kw)
def inset(x,y,w,h):
    a=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    a.axis('off');imgs.append((x,y,w,h,a))
    return a
def finish(name):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    crops=[]
    for x,y,w,h,a in imgs:
        if a.axison:
            # Include tick marks and labels in the editable file's plot insets.
            bounds=mpl.transforms.Bbox.union([other.get_tightbbox(renderer) for other in fig.axes
                    if other is a or other in a.get_shared_x_axes().get_siblings(a)])
            x,y,w,h=bounds.x0-1,H-bounds.y1-1,bounds.width+2,bounds.height+2
        crops.append((x,y,w,h))
    save(fig,name,False)
    im=Image.open(OUT/(name+'.png'))
    for x,y,w,h in crops:
        buf=io.BytesIO()
        im.crop(tuple(round(t*3.5) for t in (x,y,x+w,y+h))).save(buf,format='PNG')
        vert(x,y,w,h,'shape=image;aspect=fixed;image=data:image/png,'+base64.b64encode(buf.getvalue()).decode()+';')
    ET.ElementTree(doc).write(ROOT/(name+'.drawio'),encoding='utf-8',xml_declaration=True)
def block(x,y,count=6,w=14,h=30):
    for i in range(count):
        col=['#a0d9fb','#a0d9fb','#a0d9fb','#a7e2cd','#a7e2cd','#ffcf67','#ffcf67','#f99685'][i]
        a=x+i*w
        box(a,y,w,h,'',(col,'#294860'),r=0,lw=.7)
        path((a,y),(a+9,y-10),(a+w+9,y-10),(a+w,y),arr=False,c='#294860',lw=.72)
    a=x+count*w
    path((a+9,y-10),(a+9,y+h-10),(a,y+h),c='#294860',lw=.72,arr=False)
def graph(x,y,w,h):
    a=inset(x,y,w,h);a.set(xlim=(0,1),ylim=(0,1))
    pts=np.array([[.08,.23],[.14,.81],[.66,.82],[.91,.29],[.49,.45],[.51,.11]])
    for k,l in [(0,1),(1,2),(2,3),(3,5),(5,0),(1,4),(3,4),(4,0),(4,2),(4,5)]:
        a.plot(*pts[[k,l]].T,lw=1,c=slate,zorder=0)
    a.scatter(*pts.T,c=[blue,green,blue,green,red,blue],edgecolor='white',s=72)
def fan(x,y,w,h,refine=False):
    a=inset(x,y,w,h);a.set(xlim=(-.05,1.05),ylim=(-1.15,1.15))
    t=np.linspace(0,1,60)
    for i,v in enumerate(np.linspace(-.97,.97,8)):
        pos=v*(.18*t+.82*t**2)+(.12*np.sin(t*np.pi) if refine else 0)
        c=[blue,blue,green,green,red,gold,purple,slate][i]
        if refine:a.fill_between(t,pos-.105*t,pos+.105*t,color=c,alpha=.18)
        a.plot(t,pos,c=c,lw=1.15);a.scatter(1,pos[-1],c=c,s=9)
def probs(x,y,w,h):
    a=inset(x,y,w,h);d=get('rounD',2)
    p=d['pred'][d['rows'][24]['f'],d['e']][-1]
    a.bar(range(9),p,color=[blue]*8+[red])
    a.axhline(0,color=ink)
def qtp():
    start(555)
    panel(5,5,575,242,'(a) 时空交互编码')
    panel(592,5,603,242,'(b) 多模态分位数预测')
    panel(5,275,750,275,'(c) 运动条件细化')
    panel(767,275,428,275,'(d) 分布校准与输出')
    d=get('rounD',2)
    scene(inset(19,20,133,73),d,24,1,1.82)
    txt(85,109,'历史轨迹',16)
    graph(31,126,109,61);txt(85,201,'交互图',16)
    go(153,182,57);go(143,182,156)
    box(182,27,105,60,'时序卷积',B)
    box(182,126,105,60,'边编码',G)
    block(320,48,5,14,24);txt(360,90,'膨胀 1/2/4',14)
    go(287,315,57)
    box(315,126,98,60,'交叉注意',R)
    go(287,315,156)
    path((368,99),(368,126));txt(388,111,'Q',14)
    path((401,57),(446,57),(446,82),(468,82))
    path((413,156),(446,156),(446,126),(468,126))
    box(468,55,94,98,'场景\n融合',S,19)
    box(468,177,94,32,'域嵌入',O,15)
    path((515,177),(515,153))
    go(562,620,104)
    box(620,42,53,128,'场\n景\n特\n征',B)
    box(708,30,114,52,'模态查询',G)
    box(708,127,114,52,'概率头',S)
    go(673,708,56);go(673,708,153)
    block(853,44,8,11,26);txt(901,92,'8 个模态',15)
    go(822,846,56);go(956,984,56)
    box(984,30,94,52,'分位数头',R)
    box(984,124,94,58,'恒速先验',O,16)
    path((1031,124),(1031,82))
    fan(1101,17,77,78);go(1078,1101,56)
    probs(868,119,74,55);go(822,863,153)
    txt(904,192,'模态权重',15)
    path((1179,55),(1185,55),(1185,261),(19,261),(19,364),(40,364))
    path((943,152),(960,152),(960,193),(1084,193),(1084,261),arr=False)
    path((646,170),(646,261),arr=False)
    box(40,341,110,46,'场景特征',B)
    box(40,287,110,42,'运动特征',G)
    path((150,308),(168,308),(168,351),(191,351))
    go(150,191,375)
    box(191,334,102,60,'机动融合',R)
    box(40,437,110,51,'轨迹几何',S)
    path((19,364),(19,462),(40,462))
    block(195,449,6,14,29)
    go(150,191,462)
    txt(241,310,'5 类机动',15)
    path((293,364),(322,364),(322,397),(345,397))
    path((293,462),(322,462),(322,428),(345,428))
    box(345,331,60,162,'模\n态\n自\n注\n意',B,18)
    box(441,307,119,50,'曲线控制点',G)
    box(441,383,119,50,'区间缩放',O)
    box(441,459,119,50,'权重修正',S)
    for yy in (332,408,484):
        path((405,408),(422,408),(422,yy),(441,yy))
    box(600,323,126,174,'',('#f6fafb','#86a2af'))
    fan(612,332,102,108,True)
    txt(663,467,'轨迹分布',17)
    for y,z in [(332,350),(408,408),(484,466)]:path((560,y),(580,y),(580,z),(600,z))
    go(726,791,408)
    box(791,314,60,184,'分\n布\n解\n码',R,20)
    box(886,311,110,50,'共形校准',G)
    box(886,385,110,50,'模态概率',B)
    box(886,459,110,50,'模态外概率',O)
    for yy in (336,410,484):path((851,408),(867,408),(867,yy),(886,yy))
    fan(1030,294,143,91,True);go(996,1028,336)
    probs(1034,404,135,84)
    go(996,1028,410);go(996,1028,484,c=red)
    finish('QTP框架1')

def tinyplot(x,y,w,h,d,ks,cc):
    a=inset(x,y,w,h)
    for k,c in zip(ks,cc):a.plot(timing(d),[r[k] for r in d['rows']],color=c,lw=1.35)
    a.set_xlim(0,10);a.set_ylim(bottom=0)
    a.axhline(.05,c=slate,lw=.6,ls='--')
    path((x,y),(x,y+h),(x+w,y+h),arr=False,lw=.9)
def overall():
    start(606)
    d=get('rounD',2);i=36
    panel(5,5,528,263,'(a) 交通场景与轨迹预测')
    panel(545,5,650,263,'(b) 动作条件接触风险')
    panel(5,295,536,306,'(c) 时序知识图谱与风险预算')
    panel(553,295,642,306,'(d) 可规避性判定')
    scene(inset(18,24,147,86),d,i,1,1.7)
    txt(92,125,'轨迹观测',16)
    graph(39,147,105,59);txt(92,221,'交互图',16)
    box(207,32,63,174,'QTP',R,22)
    path((165,67),(186,67),(186,86),(207,86))
    path((145,175),(186,175),(186,151),(207,151))
    box(307,36,100,56,'分位数',B)
    box(307,152,100,56,'模态权重',G)
    path((270,120),(286,120),(286,64),(307,64))
    path((286,120),(286,180),(307,180))
    fan(432,20,85,85,True);probs(436,145,77,58)
    go(407,430,64);go(407,430,180)
    path((517,63),(539,63),(539,120),(570,120))
    path((515,180),(539,180),(539,120),arr=False)
    box(570,40,57,160,'动\n作\n推\n演',B,19)
    box(664,28,139,55,'已知模态积分',G)
    box(664,148,139,55,'模态外接触',O)
    for y in [55,176]:path((627,120),(644,120),(644,y),(664,y))
    box(842,40,56,160,'风\n险\n聚\n合',R,19)
    for y in [55,176]:path((803,y),(822,y),(822,120),(842,120))
    go(898,929,120)
    for n,(k,t) in enumerate([('keep','保持'),('best','紧急')]):
        heat(inset(935+n*125,55,115,116),d,2,i,k,.63,1)
        txt(993+n*125,192,t,16)
    path((539,120),(539,281),(22,281),(22,429),(42,429))
    path((898,157),(917,157),(917,218),(1035,218),(1035,281),(581,281),(581,364),(605,364))
    graph(42,377,114,102);txt(99,502,'动态图',16)
    box(188,345,121,53,'事件差分',B)
    box(188,465,121,53,'制动边界',G)
    box(347,345,137,53,'预算更新',R)
    box(347,465,137,53,'持续性门控',O)
    for y in [371,491]:
        path((156,429),(171,429),(171,y),(188,y));go(309,347,y)
    path((484,371),(520,371),(520,446),(605,446))
    path((484,491),(520,491),(520,526),(605,526))
    box(605,332,127,64,'动作风险',B)
    box(605,416,127,60,'有效阈值',G)
    box(605,496,127,60,'边界证据',O)
    box(775,343,64,202,'机\n会\n约\n束',R,21)
    for y in (364,446,526):go(732,775,y)
    go(839,878,446)
    tinyplot(881,343,278,100,d,['p','c','u'],[blue,green,red])
    a=inset(881,454,278,16);phasebar(a,d)
    for k,t in enumerate(phname[:4]):
        x=894+k*73
        box(x-6,496,12,12,'',(phasec[k],phasec[k]),r=1)
        txt(x,531,t,15)
    finish('研究总体框架')
def unknown():
    start(541)
    u=json.loads((ROOT/'unknown.json').read_text());d=get('highD',0)
    f=19069;o=d['tr'][908][f];e=d['tr'][911][f]
    mu=np.array(o.position)+np.array(o.velocity)*2
    for j,title in enumerate(['(a) 初始车位','(b) 保持速度','(c) 制动减速']):
        x=5+399*j;panel(x,5,390,257,title)
        a=inset(x+12,19,366,147)
        if not j:
            mapview(a,d,361.5,19.8,19,7.6)
            for s,col in [(o,'#ffbe36'),(e,'#65dafa')]:
                car(a,s,col,True)
                a.arrow(*s.position,-6,0,width=.1,head_width=.52,head_length=.9,color=col,length_includes_head=True)
            txt(x+195,184,'highD  记录 06  帧 19069',17)
            txt(x+195,214,'前车 908     后车 911',17)
        else:
            key1='0' if j==1 else '4';a1=u[key1]
            mapview(a,d,mu[0]+2,20,19,7.6)
            xx,zz=np.meshgrid(np.linspace(mu[0]-17,mu[0]+21,260),np.linspace(12.4,27.6,118))
            v=np.exp(-((xx-mu[0])**2+(zz-mu[1])**2)/32)
            a.imshow(v,extent=[xx.min(),xx.max(),zz.min(),zz.max()],origin='lower',cmap='YlOrRd',alpha=.86*v**.6)
            for k in (4,8):a.add_patch(plt.Circle(mu,k,ec='white',lw=.86,ls='--' if k==8 else '-',fill=False))
            a.scatter(*mu,c='black',marker='+',s=50,zorder=9)
            pos=np.array(a1['xy'][9])
            car(a,e,'#65dafa',loc=pos)
            a.text(.96,.89,'2.0 s',color='white',ha='right',transform=a.transAxes,fontsize=10)
            txt(x+195,185,'条件接触概率  %.2f%%'%(100*a1['q'][9]),19,blue if j==1 else red)
            txt(x+195,214,['','保持当前速度','制动减速度 4 m/s²'][j],16)
    panel(5,273,615,263,'(d) 模态外条件接触概率')
    a=inset(82,299,513,146);a.axis('on')
    for k,c,l in [('0',blue,'保持'),('4',red,'制动')]:
        a.plot(T,np.array(u[k]['q'])*100,c=c,label=l,marker='o' if k=='0' else 's',ms=3.2,lw=1.45)
    grid(a,'预测时距 / s','单步概率 / %');a.set(xlim=(0,3),ylim=(0,16));a.legend(loc='upper left')
    a.axvline(2,c=slate,ls=':',lw=.95)
    panel(633,273,562,263,'(e) 3 s 模态外风险贡献')
    box(661,294,505,44,'前车模态外概率  %.6f'%u['p'],S,18)
    for x,l in zip([714,878,1081],['动作','条件累计概率','加权风险']):txt(x,369,l,17)
    path((659,389),(1166,389),arr=False,lw=1)
    for n,k in enumerate(('0','4')):
        for x,l in zip([714,878,1081],[['保持','制动'][n],'%.2f%%'%(u[k]['union']*100),'%.7f'%u[k]['weighted']]):
            txt(x,414+49*n,l,19,[blue,red][n])
    path((659,490),(1166,490),arr=False,lw=1)
    finish('模态外接触风险')
def kg():
    start(473)
    panel(5,5,1190,201,'(a) 时序知识图谱与双通道修正')
    box(28,25,124,52,'车辆状态',B);box(28,114,124,52,'预测分布',G)
    graph(202,37,128,112)
    for y in (51,140):path((152,y),(174,y),(174,93),(201,93))
    box(371,27,119,132,'时序快照',S);go(330,371,93)
    for y,t,u,col in [(51,'关系变化','预算收紧',B),(140,'制动边界','持续性门控',G)]:
        box(542,y-26,137,52,t,col);box(728,y-26,132,52,u,col)
        path((490,93),(515,93),(515,y),(542,y));go(679,728,y)
        path((860,y),(886,y),(886,93),(910,93))
    box(910,27,60,132,'风\n险\n判\n定',R);go(970,1006,93)
    d=get('exiD',2);tinyplot(1009,44,155,89,d,['p','lrp'],[blue,red])
    for j,(s,i) in enumerate([('highD',0),('exiD',2)]):
        x=5+601*j;d=get(s,i)
        panel(x,218,589,249,f"({chr(98+j)}) {s}  车辆 {d['e']}")
        scene(inset(x+18,260,175,105),d,peak(d),1.08,1.67)
        txt(x+105,389,'风险峰值帧',16)
        a=inset(x+259,250,306,130);a.axis('on')
        a.plot(timing(d),[r['eps'] for r in d['rows']],c=blue,lw=1.5,label='预算')
        a.set_ylim(0,.056);a.set_xlim(0,10);grid(a,'时间 / s','风险预算')
        a.axhline(.05,c=slate,lw=.9,ls='--')
        b=a.twinx();b.spines['right'].set_visible(True)
        b.plot(timing(d),[r['lrp'] for r in d['rows']],c=red,lw=1.2);b.set_ylim(0,1);b.set_yticks([0,.5,1]);b.tick_params(axis='y',colors=red,labelsize=7)
        a.tick_params(axis='y',colors=blue)
        txt(x+404,235,'制动边界越界概率（右轴）',14,red)
    finish('知识图谱架构')
if __name__=='__main__':
    for k in sys.argv[1:] or ['qtp','overall','unknown','kg']:globals()[k]()
