from art import *
sys.path.insert(0,str(home.parent))
from replay import geometry,sat_margin,choose
from core import inputs,ref
def panel(a,title):
    a.set_title(title,loc='left',weight='bold',fontsize=8.6,pad=5)
def parts(c,i,act,d):
    s,_=inputs([c.obj],[c.cur[i]],[c.pred[i]])
    idx=act+3*d if act else 0
    h,step=[z[0,idx,4::5] for z in ref(s)]
    assert abs(step[-1]-c.row['pair'][d][act][c.ids.index(i)])<1e-5
    return h,step
def corners(point,yaw,w,l):
    return np.array([[-l,w],[l,w],[l,-w],[-l,-w]])*.5@np.array([[np.sin(yaw),np.cos(yaw)],[-np.cos(yaw),np.sin(yaw)]])+point
def diagnostic():
    rows=[]
    for n in ['inD','rounD','highD','exiD','switch']:
        c=data(n)
        for i in ([80,76] if n=='switch' else [c.p]):
            g=np.array([[(*c.tr[i][f].position,c.tr[i][f].yaw) for f in range(c.f+1,c.f+76)]])
            gaps=np.stack([sat_margin([c.obj],[c.cur[i]],g[:,j-1:j],np.array([j/25]))[0] for j in range(1,76)],-1)
            for d in (0,1):
                for a in range(4):
                    u,v=parts(c,i,a,d)
                    ix=np.where(gaps[d,a]<=0)[0]
                    for j in range(15):
                        rows.append([n,c.rid,c.e,c.f,i,2*a,[.7,1.1][d],(j+1)/5,u[j],v[j],gaps[d,a,5*j+4],gaps[d,a].min(),(1+ix[0])/25 if len(ix) else np.nan])
    pd.DataFrame(rows,columns='case file ego frame other brake delay time step cumulative SAT_axis min_axis first_contact'.split()).to_csv(home/'cases.csv',index=False)
def dilemma():
    f,a=frame(116)
    txt(a,3,107,'(a)  同一时刻的车间距示意',size=9,weight='bold',ha='left')
    ar(a,[(179,107),(220,107)],ink)
    txt(a,244,107,'(b)  保持和制动下的接触分值',size=9,weight='bold',ha='left')
    for row,y in enumerate([72,25]):
        txt(a,15,y,['保持','制动'][row],size=9)
        a.add_patch(Rectangle((32,y-16),194,32,fc='#D5DEE4',ec='none'))
        for side in [-1,1]:
            a.plot([32,226],[y+side*14]*2,lw=.9,color='white',ls=(0,(9,3)))
        x=119 if row else 149
        for k,(xx,col) in enumerate([(57,plum),(x,ego),(198,target)]):
            car(a,(xx,y),np.pi/2,16,33,col,edge=ink)
            if not row:txt(a,xx,94,['后车','自车','前车'][k],size=8.2)
        for x1,x2,color in [(76,x-18,red if row else grey),(x+18,179,teal if row else grey)]:
            a.add_patch(FancyArrowPatch((x1,y),(x2,y),color=color,lw=1.15,arrowstyle='<->',mutation_scale=7,shrinkA=0,shrinkB=0))
    a.plot([233,233],[5,114],lw=.6,c='#B5C2CA')
    for x,t in zip((259,307,411,466),('对象','保持','制动','变化量')):txt(a,x,91,t,grey,8.1)
    for j,(name,u,v) in enumerate([('前车',.4,.02),('后车',.01,.20),('场景',.406,.216)]):
        y=70-26*j
        co=red if v>u else teal
        if j==1:box(a,241,y-11,253,22,'#FBE1D8')
        if j==2:a.plot([242,494],[32,32],c='#8299AD',lw=.6)
        txt(a,259,y,name,ink,8.7)
        txt(a,307,y,f'{u:.3f}',ink,9.1)
        txt(a,411,y,f'{v:.3f}',ink,9.1)
        txt(a,466,y,f'{v-u:+.3f}',co,9.2,'bold')
        for x,t in [(330,u),(358,v)]:
            a.add_patch(Rectangle((x,y-7),19,14,fc='white',ec='#BCCAD6',lw=.5))
            a.add_patch(Rectangle((x,y-7),19*t/.45,14,fc=grey if x==330 else co,ec='none'))
        ar(a,[(350,y),(357,y)],ink,.7,5.5)
    save(f,'01_tradeoff')
def frame(H):
    f=plt.figure(figsize=(width,width*H/500))
    a=f.add_axes([0,0,1,1]);a.set(xlim=(0,500),ylim=(0,H));a.axis('off');return f,a
def box(a,x,y,w,h,fill,edge=None,r=2,lw=.65,ls='-'):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',ec=edge or fill,fc=fill,lw=lw,ls=ls))
def txt(a,x,y,t,col=ink,size=8,weight='normal',ha='center',**kw):
    a.text(x,y,t,color=col,fontsize=size,ha=ha,va='center',weight=weight,**kw)
def ar(a,points,c=ink,lw=.86,head=7):
    p=np.array(points)
    if len(points)>2:a.plot(*p[:-1].T,lw=lw,c=c)
    a.add_patch(FancyArrowPatch(p[-2],p[-1],mutation_scale=head,color=c,lw=lw,shrinkA=0,shrinkB=0,arrowstyle='-|>'))
def stack(a,x,y,w,h,col,N=6):
    for j in range(N):
        t=x+j*3
        a.add_patch(Polygon([[t,y],[t+w,y+4],[t+w,y+h+4],[t,y+h]],fc=shade(col,.23+j*.11),ec=shade(col,-.24),lw=.55))
    for k in range(1,5):
        a.plot([t,t+w],[y+h*k/5,y+h*k/5+4],lw=.42,color=col)
def architecture():
    H=247
    f,a=frame(H)
    sea,sky,ochre,rose='#A0E5D1','#A6D5F5','#FFD480','#FAB6AE'
    navy='#172736'
    def block(x,y,w,h,fill,caption,fs=8.1):
        box(a,x,y,w,h,fill,navy,2,.76)
        txt(a,x+w/2,y+h/2,caption,ink,fs)
    def line(x1,y1,x2,y2):
        ar(a,[(x1,y1),(x2,y2)],navy,.92,7.2)
    for x,y,w,h,lab,col in [(1,133,131,112,'(a)  历史与邻域观测','#E4ECF7'),
        (141,133,358,112,'(b)  运动残差解码与评分校准','#E0F1EB'),
        (1,1,288,118,'(c)  同一预测下的动作配对','#EAE6F4'),
        (299,1,200,118,'(d)  开环评价与闭环控制','#F8ECD9')]:
        box(a,x,y,w,h,col,'#7C8A98',4,.84)
        txt(a,x+w/2,y+10,lab,navy,9.1,'bold')
    c=data('switch')
    mini=f.add_axes([7/500,166/H,68/500,68/H])
    road(mini,c,66,-60,21,21,scale=False)
    for y,t,co in [(221,'20 帧',blue),(181,'邻域',teal)]:
        stack(a,90,y-10,11,15,co,6)
        txt(a,103,y-17,t,size=8)
        line(75,y,88,y)
        line(118,y,149,y)
    txt(a,41,158,'世界坐标系',size=7.8)
    for y,t,cc in [(221,'历史残差与差商',sky),(181,'共享映射与聚合',sea)]:
        block(149,y-10,72,20,cc,t)
        ar(a,[(221,y),(229,y),(229,201),(238,201)])
    txt(a,184,201,'速度方向对齐',grey,7.8)
    stack(a,240,182,12,34,blue,6)
    txt(a,253,230,'拼接',size=8)
    txt(a,254,171,'133 维',size=8)
    line(268,201,278,201)
    for j in range(3):
        x=282+11*j
        for m in range(4-j%2):
            y=183+12*m+6*(j%2)
            if j:
                for l in range(4-(j-1)%2):
                    a.plot([x-11,x],[183+12*l+6*((j-1)%2),y],c='#587B7E',lw=.54,zorder=1.1)
            a.add_patch(Circle((x,y),2.7,fc='#68D4BF',ec=navy,lw=.56,zorder=1.3))
    txt(a,293,230,'共享 MLP',size=7.9)
    txt(a,293,171,'3 层',size=8)
    for y,t,co in [(226,'运动残差',sky),(201,'区间半宽',ochre),(176,'排序与失配',rose)]:
        ar(a,[(309,201),(317,201),(317,y),(325,y)])
        block(325,y-9,53,18,co,t)
        line(378,y,388,y)
    # Center fan and uncertainty in a common local basis (schematic).
    box(a,388,163,102,73,'white',navy,1,.7)
    u=np.linspace(0,1,40)
    for b,col in [(-1,blue),(-.62,blue),(-.34,blue),(-.12,teal),(.04,teal),(.25,teal),(.53,red),(.81,red)]:
        a.plot(401+u*79,204+u*5+21*b*u*u,color=col,lw=.78)
        a.scatter(480,209+21*b,s=7,color=col,zorder=5)
    for x in [18,37,56,74]:
        a.add_patch(Ellipse((401+x,204+x/79*5+5.25*(x/79)**2),x*.23,x*.11,angle=12,ec=teal,fc='#1A9F8033',lw=.59,zorder=4))
    car(a,(403,204),np.pi/2,10,21,aux,edge=ink,kind='blue')
    txt(a,438,174,'8 条候选＋失配分支',size=7.95)
    txt(a,321,156,'候选中心、逐时协方差与混合权重',size=8.1)
    ar(a,[(441,163),(441,126),(144,126),(144,106)])
    # Command samples and the common-draw contact test.
    box(a,9,33,89,73,'#FBFCFF',navy,1,.68)
    for j,col in enumerate([grey,blue,teal,red]):
        y=94-16*j
        a.plot([23,91],[y,y],lw=.6,c='#ABB8C4',ls=':')
        a.plot([23,83-11*j],[y,y],c=col,lw=1.35)
        txt(a,16,y,str(2*j),size=8.2)
        car(a,(83-11*j,y),np.pi/2,10,21,ego,edge=ink,kind='gold')
    txt(a,54,25,'幅值 / (m/s²)',size=8)
    line(98,70,109,70)
    box(a,109,33,71,73,'white',navy,1,.68)
    for i in range(3):
        a.add_patch(Ellipse((153,77),46-10*i,23-6*i,angle=45,ec=violet,lw=.6,fc=shade(violet,.89-.11*i)))
    car(a,(129,62),np.pi/2,13,28,ego,edge=ink,kind='gold')
    car(a,(153,77),np.pi/4,12,27,target,edge=ink,kind='green')
    for x,y,yaw in [(129,62,np.pi/2),(153,77,np.pi/4)]:
        a.add_patch(Polygon(corners([x,y],yaw,13,28),ec=red,fc='none',ls='--',lw=.78,zorder=11))
    txt(a,145,43,'四轴判交',size=8.15)
    txt(a,145,25,'共享扰动',size=8)
    line(180,70,191,70)
    from field_scenes import example,paint,cars
    mini=f.add_axes([191/500,33/H,91/500,73/H])
    c=example(1)
    road(mini,c,87,-63,16,16*73/91,actor=False)
    with np.load(home/'cache/continuous_rounD.npz') as g:
        paint(mini,g['x'],g['z'],g['scores'][2])
    cars(mini,c)
    txt(a,237,25,'连续暴露与接触',size=8)
    for y,t,v,co,co2,u,w in [(92,'固定邻车路径','两种延迟',sky,sea,'接触与转移','受限剩余场'),(49,'执行队列','前后净距',rose,ochre,'接触与暴露','滚动选档')]:
        ar(a,[(282,70),(294,70),(294,y),(308,y)])
        box(a,308,y-15,75,30,co,navy,2,.76)
        txt(a,345,y+6,t,size=8.3);txt(a,345,y-6,v,size=8.2)
        line(383,y,408,y)
        box(a,408,y-15,82,30,co2,navy,2,.76)
        txt(a,449,y+6,u,size=8.3);txt(a,449,y-6,w,size=8.2)
    a.plot([448,448,422],[34,24,24],lw=.8,c=navy)
    ar(a,[(373,24),(346,24),(346,34)],navy,.8,5)
    txt(a,397,24,'更新车位',size=7.8)
    save(f,'02_architecture')
def forecast():
    c=data('inD');i=c.e
    xy,cv,p=c.pred[i]
    truth=np.array([c.tr[i][f].position for f in range(c.f+5,c.f+76,5)])
    top=p[:-1].argmax()
    delta=truth-xy
    u,b,z=np.moveaxis(cv,-1,0)
    m=np.sqrt(((delta[:,:,0]**2*z+delta[:,:,1]**2*u-2*delta[:,:,0]*delta[:,:,1]*b)/(u*z-b*b)).clip(min=0)/(-2*np.log(.05)))
    q=json.loads((root/'region.json').read_text())
    adj=m*q['groups']['inD']['q']/q['path_q']['inD']
    print('coverage',m.min(0).max(),m.max(1).min(),adj.max(1).min())
    f,a=frame(158)
    ade=np.linalg.norm(delta,axis=-1).mean(1)
    best=ade.argmin()
    txt(a,2,149,'(a)  同一组候选的两种排序',size=8.6,weight='bold',ha='left')
    for x,t in [(13,'编号'),(51,'预测权重'),(108,'实测 ADE/m')]:txt(a,x,132,t,grey,8.1)
    for k in range(8):
        y=117-12*k
        if k in (best,top):box(a,2,y-5.9,136,11.7,'#D0EAE5' if k==best else '#FFE1AB',r=0)
        txt(a,13,y,str(k+1))
        txt(a,51,y,f'{p[k]:.3f}',gold if k==top else ink,8.3,'bold' if k==top else 'normal')
        txt(a,108,y,f'{ade[k]:.3f}',teal if k==best else ink,8.3,'bold' if k==best else 'normal')
    txt(a,69,17,f'最大权重为第 {top+1} 条','#95550C',8.3)
    txt(a,69,6,f'最小误差为第 {best+1} 条',teal,8.3)
    for j,sub in enumerate([m,adj]):
        x=159+178*j
        hit=sub<=1
        txt(a,x-12,149,['(b)  逐时半径，逐列检查','(c)  整轨半径，逐行检查'][j],size=8.6,weight='bold',ha='left')
        for k in range(8):
            y=117-12*k
            txt(a,x-7,y,str(k+1),grey,7.9)
            for t in range(15):
                a.add_patch(Rectangle((x+t*8.8,y-5.45),8.2,10.9,fc=(blue if not j else teal) if hit[k,t] else '#E3E9EF',ec='none'))
            txt(a,x+147,y,str(hit[k].sum()),teal if hit[k].all() else grey,8,'bold' if hit[k].all() else 'normal')
            if hit[k].all():
                ar(a,[(x+3,y),(x+128,y)],'white',.85,6)
        if j==0:
            for t in range(15):
                k=np.flatnonzero(hit[:,t])[0]
                a.plot(x+4+t*8.8,117-12*k,'o',ms=3.35,c='white')
        for t in [0,4,9,14]:
            txt(a,x+4+t*8.8,132,['0.2','1.0','2.0','3.0'][[0,4,9,14].index(t)],grey,7.8)
        txt(a,x+147,132,'计数',grey,7.6)
        txt(a,x+69,17,f'命中 {hit.any(0).sum()}/15 列    完整 {hit.all(1).sum()}/8 行',ink,8.3)
        txt(a,x+69,6,['白点可在不同行间切换','白箭头贯穿同一行的 15 格'][j],blue if not j else teal,8.2)
    save(f,'03_coverage')

def contact():
    s=pd.read_csv(home/'study/cancellation.csv')
    r=s.query("ds=='rounD' and r==13 and e==66 and f==2453 and object==65 and a==3 and delay==1.1").iloc[0]
    same=r.base-r.B
    a0=1-r.base-r.H
    assert abs(same+r.H-r.after)<1e-6
    f,a=frame(133)
    txt(a,4,124,'(a)  同一邻车路径在两种动作下的接触状态',size=8.9,weight='bold',ha='left')
    txt(a,269,124,'(b)  新增接触如何被抵消',size=8.9,weight='bold',ha='left')
    for x,t in [(93,'制动后接触'),(165,'制动后无接触'),(228,'保持合计')]:txt(a,x,103,t,grey,8.4)
    for y,t,v in [(79,'保持接触',r.base),(45,'保持无接触',1-r.base),(14,'制动合计',None)]:
        txt(a,27,y,t,ink,8.1)
        if v is not None:txt(a,228,y,f'{v:.3f}',ink,9)
    for x,y,t,val,col in [(93,79,'持续',same,'#D3DDE8'),(165,79,'消除 B',r.B,'#9AD3C5'),
                            (93,45,'新增 H',r.H,'#F4B5A2'),(165,45,'均无',a0,'#E9EEF2')]:
        box(a,x-35,y-16,70,32,col,r=0)
        txt(a,x,y+6,t,ink,8.3);txt(a,x,y-6,f'{val:.3f}',ink,9.2,'bold')
    for x,v in [(93,r.after),(165,1-r.after)]:txt(a,x,14,f'{v:.3f}',ink,9)
    a.plot([256,256],[5,110],lw=.55,c='#91A4B7')
    # Waterfall y-values are absolute masses, not re-normalized by action.
    for j,(t,lo,hi,val,col) in enumerate([('保持',0,r.base,r.base,blue),('消除',same,r.base,-r.B,teal),('新增',same,r.after,r.H,red),('制动',0,r.after,r.after,blue)]):
        x=296+56*j
        a.add_patch(Rectangle((x-17,29+lo*96),34,96*(hi-lo),fc=col,ec='none'))
        txt(a,x,36+hi*96,f'{val:+.3f}' if j in (1,2) else f'{val:.3f}',col,8.7,'bold')
        txt(a,x,19,t,size=8.2)
        if j<3:
            h=lo if j==1 else hi
            a.plot([x+17,x+39],[29+96*h]*2,c=grey,lw=.6,ls='--')
    a.plot([271,488],[29,29],lw=.55,c=grey)
    txt(a,381,6,f'净变化 H - B = {r.H-r.B:.3f}，仍有 {r.H:.3f} 新增',ink,8.3)
    save(f,'04_contact')
def decision():
    c=data('switch')
    f=plt.figure(figsize=(width,2.09))
    a=f.add_axes([.07,.26,.24,.585])
    p=np.array(c.row['pair']);r=choose(p)
    for i,d in enumerate([.7,1.1]):
        time=np.arange(76)/25
        vec=geometry([c.obj],time)[0][0,i]
        for j,co in enumerate([grey,blue,teal,red]):
            if j==0 and i:continue
            a.plot(time,np.linalg.norm(vec[j]-c.center,axis=-1),lw=1.23,c=co,ls='--' if i else '-',label=['保持','2','4','6'][j] if not i else None)
    a.set(xlim=(0,3),xticks=range(4),ylim=(0,20),yticks=[0,5,10,15,20],xlabel='时距 / s',ylabel='自车位移 / m')
    a.tick_params(pad=2);a.grid(axis='y')
    a.legend(ncol=2,columnspacing=.65,handlelength=1,handletextpad=.3,borderaxespad=.07,loc='upper left',fontsize=7.2)
    panel(a,'(a)   两种响应延迟')
    ax=f.add_axes([.427,.17,.241,.65])
    matrix=np.vstack((p.max(0).T,r['risk'].max(0),r['transfer']))
    idx=[2,1,0,3,4,5,6]
    ax.imshow(matrix[idx],cmap=LinearSegmentedColormap.from_list('m',['#F1F5F8','#8BBDDB','#165D8C']),vmin=0,vmax=.8,aspect='auto')
    for n,row in enumerate(matrix[idx]):
        for j,num in enumerate(row):
            ax.text(j,n,f'{num:.3f}',ha='center',va='center',size=7.35,c='white' if num>.50 else ink)
    ax.set_xticks(range(4),[0,2,4,6]);ax.xaxis.tick_top()
    ax.set_yticks(range(7),['80','76','75','79','82','W','G'])
    ax.tick_params(length=0,pad=2)
    for sp in ax.spines.values():sp.set_visible(False)
    ax.hlines(4.5,-.5,3.5,color=ink,lw=.8)
    ax.add_patch(Rectangle((1.52,.55),1.94,.91,ec=red,fc='none',lw=1))
    f.text(.389,.94,'(b)   同一时刻的逐车分值',weight='bold',size=8.6)
    f.text(.543,.043,'制动幅值 / (m/s²)',ha='center',size=8.1)
    ax=f.add_axes([.765,.26,.223,.585])
    for i,t,col,m in [(2,'80',blue,'o'),(1,'76',red,'s')]:
        ax.plot([0,2,4,6],p.max(0)[:,i],marker=m,ms=4,lw=1.25,color=col,label=t)
    ax.axhline(.05,c=grey,lw=.68,ls=':')
    ax.set(xlim=(-.25,6.25),ylim=(0,1.),xticks=[0,2,4,6],yticks=[0,.25,.5,.75,1.],ylabel='个体分值',xlabel='制动幅值 / (m/s²)')
    ax.grid(axis='y');ax.legend(ncol=2,loc='upper right',columnspacing=.6,handlelength=1,handletextpad=.35,borderaxespad=.04,fontsize=7.2)
    panel(ax,'(c)   两辆邻车的变化')
    save(f,'05_decision')
if __name__=='__main__':
    from illustrations import tradeoff,coverage,contact,switch
    diagnostic();tradeoff();architecture();coverage();contact();switch()
