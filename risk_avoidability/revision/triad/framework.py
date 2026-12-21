from diagrams import *
def plate(mode):
    f,a=frame(194)
    A=['#b9dcf0','#f4d099','#addaC9','#D6CDF1']
    D=['#306384','#965b18','#1f705c','#5f4a8a']
    def label(x,y,w,h,t,k):
        box(a,x,y,w,h,A[k],D[k],1.6)
        txt(a,x+w/2,y+h/2,t,size=8.15)
    def group(x,y,w,h,t,k):
        box(a,x,y,w,h,'white',D[k],2,.75)
        box(a,x+.5,y+h-17,w-1,16.5,A[k],A[k],1)
        txt(a,x+6,y+h-8.5,t,ha='left',size=8.65,weight='bold')
    group(2,103,148,90,'(a)  当前状态与邻域观测',0)
    ax=f.add_axes([6/500,107/194,89/500,65/194]);c=example(0)
    scene(ax,c,examples[0][5],13);cars(ax,c);arrows(ax,c,13)
    for i,t in enumerate(['位姿','速度','尺寸']):label(100,154-21*i,44,16,t,0)
    ar(a,[(150,140),(164,140)])
    group(164,103,158,90,'(b)  邻车多模态轨迹与不确定性',0)
    label(169,151,64,18,'历史编码',0)
    label(169,111,64,20,'分位数解码',0)
    ar(a,[(201,151),(201,131)])
    ar(a,[(233,121),(250,121)])
    for j,col in enumerate([teal,gold,blue]):
        t=np.linspace(0,1,40)
        x=248+t*61;y=139+23*(j-1)*t**1.6
        for i in (12,25,38):
            a.add_patch(Ellipse((x[i],y[i]),4+i*.22,3+i*.16,angle=23*(j-1),color=col,lw=.4,alpha=.22))
        a.plot(x,y,c=col,lw=1.)
    car(a,(252,139),np.pi/2,10,22,target,edge=ink)
    ar(a,[(322,140),(336,140)])
    group(336,103,162,90,'(c)  '+('逐时积分与分块聚合' if mode==0 else '共享预测路径与车身投影'),1)
    for j,y in enumerate([153,120]):
        box(a,342,y-11,84,22,'#dce5ec','#c1cfdb',.2)
        a.plot([343,425],[y]*2,lw=1.4,color='white',ls='--')
        car(a,(366-12*j,y),np.pi/2,11,24,ego,edge=ink)
        car(a,(382,y+4),2.05,10,22,target,edge=ink)
        txt(a,462,y,['保持','机动'][j]+'检验',size=8)
    ar(a,[(417,87),(417,103)])
    group(336,1,162,86,'(d)  制动、转向与组合机动',1)
    box(a,342,8,83,55,'#dce5ec','#c1cfdb',1)
    for y in (23,48):a.plot([344,422],[y,y],lw=1.3,color='white',ls='--')
    for k,j in enumerate([-1,0,1]):
        t=np.linspace(0,1,40)
        a.plot(356+62*t,35+19*j*(3*t*t-2*t*t*t),lw=1.2,c=[blue,red,teal][k])
    car(a,(357,35),np.pi/2,11,24,ego,edge=ink)
    label(430,42,62,18,'车身边界',1)
    label(430,12,62,18,'制动延迟',1)
    ar(a,[(336,119),(329,119),(329,42),(322,42)])
    if mode==0:
        g='两级可规避水平';out='相态跟踪与动作判定';u=['舒适集残余','紧急集残余','预算与车道语义'];v=['安全','预警','危险','集内失效']
    elif mode==1:
        g='PAIRF 风险转移分解';out='动作约束与检验';u=['新增接触','消除接触','逐车净变化'];v=['场景阈值','对象上限','实测回放','交互仿真']
    else:
        g='可规避性与对象转移';out='受限动作选择';u=['两级残余','四级相态','PAIRF 逐车新增'];v=['基准动作','残余上限','减小新增','回放复核']
    group(164,1,158,86,'(e)  '+g,2)
    for j in range(2):
        label(170+75*j,43,70,19,u[j],2)
        ar(a,[(205+j*75,43),(205+j*75,35),(242,35),(242,29)])
    label(187,9,110,20,u[2],2)
    ar(a,[(164,42),(150,42)])
    group(2,1,148,86,'(f)  '+out,3)
    for j in range(4):label(8+j%2*71,43-j//2*31,64,20,v[j],3 if mode else j)
    save(f,['levels','pairs','chain'][mode])
if __name__=='__main__':
    for k in range(3):plate(k)
