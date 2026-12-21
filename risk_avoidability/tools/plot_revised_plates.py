"""Render the publication plates from the archived LevelX outputs."""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches, colors
from matplotlib.lines import Line2D
from matplotlib.transforms import Affine2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.viz import background as BG, style as S, i18n
from tools.plot_scenario_figs import draw_action_fan, tr_behavior, view_box

OUT = ROOT / "docs" / "修订图件" / "结构与案例"
S.apply("zh")
i18n.set_lang("zh")
plt.rcParams.update({"svg.fonttype":"none","font.size":9,"axes.unicode_minus":False})
INK, BLUE, GREEN, RED = "#202629", "#2f668b", "#148267", "#ac362f"
SKY, MINT, SAND, LILAC = "#dcecf6", "#e9f0db", "#f9edcf", "#e9e4ed"
PHASE = {"occurrence":"不可规避","warning":"预警","safe":"安全","danger":"危险","impact":"已接触"}
HEAT = colors.LinearSegmentedColormap.from_list("contact", [
    (0,(.09,.06,.17,0)),(.035,(.15,.12,.37,.22)),(.16,(.17,.29,.68,.66)),
    (.33,(.08,.61,.79,.84)),(.55,(.24,.77,.56,.89)),(.72,(1,.85,.22,.91)),
    (.87,(1,.45,.07,.96)),(1,(.73,.08,.045,.97))])
TRACK = ["#996420","#246d9b","#148267","#a15579","#7464a1","#ba572f","#538c91",
         "#7c8135","#2e485e","#b3892b","#98464b","#5a7567"]
def cases(ds):
    return json.loads((ROOT/"runs"/"paper"/(ds+".json")).read_text("utf8"))["cases"]
def publish(fig,name,vector=True):
    OUT.mkdir(exist_ok=True,parents=True)
    fig.savefig(OUT/(name+".png"),dpi=300,facecolor="white")
    if vector:
        fig.savefig(OUT/(name+".svg"),facecolor="white")
    plt.close(fig)
def map_scene(ax,ds,case,act,ids=True):
    catalog=ROOT/"highD_inD_exiD_rounD"/(ds+"-dataset")
    dd=next(catalog.rglob("%02d_recordingMeta.csv"%case["recording"])).parent
    img,extent=BG.load(ds,case["recording"],str(dd))
    if img is None:raise FileNotFoundError(str(dd))
    arr=np.asarray(img)[...,:3]
    ax.imshow(arr*.56,extent=extent,origin="upper",zorder=0)
    fld=case["field"] if act["frame"]==case["peak_frame"] else act["field"]
    g=np.asarray(fld["grid"])
    xlo,xhi,ylo,yhi=fld["extent"]
    dx=(xhi-xlo)/(g.shape[1]-1); dy=(yhi-ylo)/(g.shape[0]-1)
    ax.imshow(g,extent=[xlo-dx/2,xhi+dx/2,ylo-dy/2,yhi+dy/2],origin="lower",cmap=HEAT,vmin=0,vmax=1,
              interpolation="bicubic",interpolation_stage="data",alpha=.88,zorder=1)
    draw_action_fan(ax,act,lw=.86,show_hull=True,zbase=4)
    agents=act.get("agents",case["agents"])
    ego=next(a for a in agents if a["is_ego"])
    x0,x1,y0,y1,_=view_box(ds,ego,extent)
    for a in agents:
        S.obb(ax,a["x"],a["z"],a["yaw"],max(.5,a["l"]),max(.4,a["w"]),
              "#ffce59" if a["is_ego"] else "#a4c7dd","#283744",.55,zorder=10)
        if ids and x0<a["x"]<x1 and y0<a["z"]<y1:
            t=ax.annotate(str(a["id"]),(a["x"],a["z"]),xytext=(0,3.8),textcoords="offset points",
                          ha="center",color="white",fontsize=6.4,clip_on=True,zorder=12)
            t.set_path_effects(S.halo(1.3))
    ax.set(xlim=(x0,x1),ylim=(y1,y0) if BG.y_is_down(ds) else (y0,y1),xticks=[],yticks=[])
    ax.set_aspect("equal",adjustable="box")
    return ego

def scenario(ds):
    fig=plt.figure(figsize=(11.3,7.18))
    grid=fig.add_gridspec(3,3,left=.062,right=.954,top=.88,bottom=.178,
        width_ratios=[1,1,1],height_ratios=[1.52,.86,1.23],wspace=.24,hspace=.46)
    for j,c in enumerate(cases(ds)):
        act=next(a for a in c["actions"] if a["frame"]==c["peak_frame"])
        assert act["consistent"] and abs(act["t_s"]-c["peak_t_s"])<1e-6
        m=fig.add_subplot(grid[0,j]);ego=map_scene(m,ds,c,act)
        # Label the two actors in the adjacent margin so the heat corridor stays visible.
        neighbor=min((a for a in c["agents"] if not a["is_ego"]),key=lambda a:np.hypot(a["x"]-ego["x"],a["z"]-ego["z"]))
        wide=ds in ("highD","exiD")
        if not wide:
            m.annotate(f"邻车 {neighbor['id']} · {neighbor['speed']:.1f} m/s",
                       (neighbor['x'],neighbor['z']),xytext=(.025,.94),
                       textcoords='axes fraction',ha='left',va='top',fontsize=7.1,
                       bbox=dict(fc='white',ec='#646e73',alpha=.92,lw=.5,pad=1.8),
                       arrowprops=dict(arrowstyle='-',color='#d9dddf',lw=.72),zorder=16)
        if wide:
            for actor,mark,yy in [(ego,"主车",1.16),(neighbor,"邻车",-.16)]:
                m.annotate(f"{mark} {actor['id']} · {actor.get('speed',0):.1f} m/s" if not actor['is_ego'] else f"主车 {actor['id']}",(actor["x"],actor["z"]),xytext=(.52,yy),textcoords="axes fraction",ha="center",va="center",fontsize=7.7,color=INK,bbox=dict(boxstyle="square,pad=.18",fc="white",ec="#9da7aa",lw=.5),arrowprops=dict(arrowstyle="-",lw=.75,color="#65747c"),zorder=17)
        mid=(grid[0,j].get_position(fig).x0+grid[0,j].get_position(fig).x1)/2
        fig.text(mid,.964,f"({'abc'[j]})  {tr_behavior(c['behavior'])}   ·   主车 {ego['id']}",ha="center",weight="bold",fontsize=12)
        fig.text(mid,.916,f"录像 {c['recording']:02d}   |   {act['t_s']:.2f} s   |   {ego.get('speed',next(a['speed'] for a in c['agents'] if a['is_ego'])):.1f} m/s   |   {PHASE[act['phase']]}",ha="center",fontsize=8.8)
        # Long motorway strips still reserve their upper/lower margins for metadata.
        a=fig.add_subplot(grid[1,j]);ser=c["series"];t=np.array([s["t_s"] for s in ser]);v=np.array([s["p_hit0"] for s in ser])
        a.fill_between(t,0,v,color="#bbcad3",linewidth=0);a.plot(t,v,color="#254f6d",lw=1.55)
        for field,den,col,ls in [('ttc',5,'#bb6437','--'),('thw',3,'#38836f',':')]:
            y=[np.nan if s.get(field) is None else np.clip(1-s[field]/den,0,1) for s in ser]
            a.plot(t,y,color=col,ls=ls,lw=1.05)
        a.axvline(act['t_s'],color='#944532',lw=.9);a.scatter(act['t_s'],act['p_hit0'],s=22,color='#a3462f',edgecolors="white",lw=.5,zorder=8)
        a.set(xlim=(t[0],t[-1]),ylim=(0,1.08),yticks=[0,.5,1],xlabel="时间 / s")
        if j==0:a.set_ylabel("风险指标")
        S.tidy(a);a.tick_params(labelsize=8,pad=1)
        for i,s in enumerate(ser):
            next_t=t[i+1] if i+1<len(t) else t[-1]
            a.axvspan(t[i],next_t,ymin=0,ymax=.045,fc=S.PHASE_COLORS.get(s["phase"],"#60656a"),ec="none",zorder=6)
        b=fig.add_subplot(grid[2,j])
        agents=sorted(c["agents"],key=lambda a:(not a["is_ego"],a["id"]))
        for k,agent in enumerate(agents):
            xy=np.asarray(c["tracks"][str(agent["id"])])
            color=TRACK[k%len(TRACK)]
            b.plot(xy[:,1],xy[:,2],c=color,lw=1.75 if k==0 else 1.03,alpha=1 if k==0 else .83,
                   label=str(agent['id']),zorder=4 if k==0 else 3)
            b.scatter(agent["x"],agent["z"],s=24 if k==0 else 14,c=color,edgecolors="white",lw=.4,zorder=6)
        b.set_xlabel("X / m",labelpad=1)
        if j==0:b.set_ylabel("Y / m")
        if ds in ('inD','rounD'):
            b.set_aspect('equal',adjustable='datalim')
        else:
            lo,hi=b.get_ylim()
            span=max(hi-lo,24 if ds=='highD' else 30)
            mid=(lo+hi)/2
            b.set_ylim(mid-span/2,mid+span/2)
        if ds=='highD':b.invert_yaxis()
        b.xaxis.set_major_locator(MaxNLocator(5));b.yaxis.set_major_locator(MaxNLocator(4));S.tidy(b,grid_axis='both');b.tick_params(labelsize=8,pad=1)
        b.legend(ncol=4,loc='upper center',bbox_to_anchor=(.50,-.25),fontsize=6.8,frameon=False,
                  columnspacing=.7,handlelength=1.25,handletextpad=.28,labelspacing=.15)
    fig.text(.061,.03,'候选轨迹：绿线达标，红线超限。轨迹圆点与地图同帧；车号图例首项为主车。',fontsize=8.1)
    fig.legend(handles=[Line2D([],[],c='#254f6d',label='保持动作接触概率'),Line2D([],[],c='#bb6437',ls='--',label='1−TTC/5 s'),Line2D([],[],c='#38836f',ls=':',label='1−THW/3 s')],loc='lower right',bbox_to_anchor=(.967,.026),ncol=3,frameon=False,fontsize=7.6)
    fig.legend(handles=[patches.Patch(fc=S.PHASE_COLORS[k],label=v) for k,v in [(k,PHASE[k]) for k in S.PHASE_ORDER]],loc="lower right",bbox_to_anchor=(.968,.0),ncol=4,frameon=False,fontsize=7.4)
    # Each plate uses exactly the same probability-to-colour mapping.
    bar=fig.add_axes([.961,.651,.008,.18])
    fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0,1),cmap=HEAT),cax=bar,ticks=[0,.5,1])
    bar.tick_params(labelsize=6.5,pad=1.5)
    publish(fig,ds+'三行案例',False)
class Plate:
    """A fixed-coordinate plate for routing arrows between named computational stages."""
    def __init__(self,height):
        self.h=height
        self.fig=plt.figure(figsize=(11.8,11.8*height/100))
        self.ax=self.fig.add_axes([0,0,1,1])
        self.ax.set(xlim=(0,100),ylim=(height,0));self.ax.axis("off")
    def text(self,x,y,t,fs=11,**kw):
        self.ax.text(x,y,t,ha=kw.pop('ha','center'),va='center',fontsize=fs,color=kw.pop('color',INK),**kw)
    def rect(self,x,y,w,h,fc="white",ec="#667078",lw=.8,ls="-"):
        self.ax.add_patch(patches.Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw,ls=ls))
    def group(self,x,y,w,h,title,fc):
        self.rect(x,y,w,h,fc,"#677077",.85,(0,(4,2)))
        self.text(x+1.2,y+1.65,title,11.3,ha="left",weight="bold")
    def block(self,x,y,w,h,t,fc="white",fs=10.4):
        self.rect(x,y,w,h,fc);self.text(x+w/2,y+h/2,t,fs)
    def route(self,*pts,c="#404951",lw=1.15):
        for a,b in zip(pts[:-2],pts[1:-1]):
            self.ax.plot([a[0],b[0]],[a[1],b[1]],c=c,lw=lw)
        self.ax.annotate("",xy=pts[-1],xytext=pts[-2],arrowprops=dict(arrowstyle="-|>",color=c,lw=lw,shrinkA=0,shrinkB=.65,mutation_scale=11))
    def inset(self,x,y,w,h):
        return self.fig.add_axes([x/100,(self.h-y-h)/self.h,w/100,h/self.h])
    def car(self,x,y,col=BLUE,angle=0,scale=1):
        transform=Affine2D().scale(scale).rotate_deg(angle).translate(x,y)+self.ax.transData
        for geom,fc in [((-2,-.83,4,1.66),col),((-.90,-.68,1.8,1.36),"#f6fafb"),((.86,-.65,.48,1.30),"#78909d"),((-1.3,-.65,.36,1.30),"#78909d")]:
            self.ax.add_patch(patches.FancyBboxPatch(geom[:2],geom[2],geom[3],boxstyle="round,pad=0.02,rounding_size=.19",fc=fc,ec=INK,lw=.42,transform=transform))
    def road(self,x,y,w,h):
        self.rect(x,y,w,h,"#eeeeeb","#babcb9",.5)
        for k in (1,2):self.ax.plot([x,x+w],[y+k*h/3]*2,ls=(0,(5,3)),color="#94999b",lw=.8)
    def graph(self,x,y,s=1,change=False):
        pos=np.array([[-4,-2.3],[4,-1.9],[3,2.4],[-3.6,2.2],[0,0]])*s+[x,y]
        for i,j in [(0,4),(1,4),(2,4),(3,4),(0,1)]+([(2,1)] if change else []):
            self.ax.plot(pos[[i,j],0],pos[[i,j],1],c=RED if change and (i,j)==(2,1) else '#7c898a',lw=1)
        for i,(xx,yy) in enumerate(pos):
            self.ax.add_patch(patches.Circle((xx,yy),.88*s,fc='#87b9d7' if i==4 else '#f4dcaf',ec='#626d73',lw=.65))
            self.text(xx,yy,'e' if i==4 else str(i+1),7.5)
    def snap(self,x,y,w,h,variant):
        self.road(x,y,w,h)
        self.car(x+w*.28,y+h*.5,BLUE,scale=.85)
        self.car(x+w*(.65-.06*variant),y+h*(.17+.13*variant),'#b98a42',angle=8 if variant==1 else 0,scale=.85)
        self.car(x+w*.78,y+h*.84,'#89959e',scale=.85)
def qtp_plate():
    p=Plate(48)
    p.group(1,.6,98,11.5,'输入    轨迹序列、交互图与速度基线','#edf3e3')
    for x in (3,27,51,75):p.rect(x,3.2,22,6.8)
    p.snap(3.6,3.8,20.8,5.5,1);p.graph(38,6.6,.90)
    xx=np.linspace(52.5,71.5,70)
    p.ax.plot(xx,8-.01*(xx-52.5)**2,c=BLUE,lw=2);p.car(65,6.4,BLUE,-15,.8)
    p.route((78,8),(93,8));p.route((80,9),(80,4));p.car(85.2,7.1,BLUE,scale=.86);p.route((87.3,7.1),(93.5,7.1),c=BLUE)
    for x,t in [(14,'历史位置与速度'),(38,'邻接关系与有向边'),(62,'目标车局部坐标'),(86,'当前速度与匀速外推')]:p.text(x,11.1,t,9.7)
    p.group(1,14.3,55.3,17.7,'编码器    每辆车沿时间轴编码，再融合邻居', '#fff6de')
    p.group(58,14.3,41,17.7,'解码器    六个可学习模态查询', '#fff6de')
    p.route((14,12.1),(14,14.3));p.route((38,12.1),(38,14.3))
    for j in range(3):
        x=3+8*j
        p.rect(x+.35,19.23,6.3,5.1,"#b8cbd4")
        p.block(x,19.6,6.3,5.1,'TCN\n'+f'd={2**j}',SKY,10)
        if j<2:p.route((x+6.3,22.1),(x+8,22.1))
    p.text(14.3,27.3,'三层因果空洞卷积',9.4)
    p.route((25.3,22.1),(29,22.1));p.block(29,19.6,12.3,5.1,'多头交叉\n注意力',SKY)
    p.block(29,26.3,12.3,4,'入边消息 K,V',"white",9);p.route((35.2,26.3),(35.2,24.7))
    p.route((41.3,22.1),(44,22.1));p.block(44,19.6,10,5.1,'融合特征\n'+r'$h_{ctx}$',SKY)
    p.route((54,22.1),(61,22.1));p.block(61,19.6,11.5,5.1,'模态混合\n'+r'$h_{ctx},e_k$',LILAC)
    p.block(61,26.3,11.5,4,'查询 1 … 6','white',9.3);p.route((66.7,26.3),(66.7,24.7))
    p.route((72.5,22.1),(76.5,22.1));p.block(76.5,19.6,19,5.1,'分位数残差头\n逐步、逐坐标输出',SKY)
    p.block(76.5,26.3,19,4,'匀速基线 + 有界残差',SAND,9.5);p.route((86,24.7),(86,26.3))
    p.group(1,34.4,98,13,'输出    模态权重与未来位置区间', '#eef3f6')
    p.route((49,24.7),(49,33.3),(30.5,33.3),(30.5,37.8))
    p.block(4.1,37.8,31.2,5.5,'分类头 → 六个模态权重与模态外质量',MINT,10)
    p.route((86,30.3),(86,33.1),(57.1,33.1),(57.1,37.8))
    p.block(41,37.8,32.1,5.5,'分位数排序 → 逐步共形校准',MINT,10)
    p.route((73.1,40.55),(77.1,40.55))
    a=p.inset(78,36.6,18.5,7.5)
    # 与图 3-1（同一 rounD 录像 04 · 主车 531 场景）保持同一案例叙事：
    # 取该场景里被 QTP 预测的参与者 535（六个模态里有一个权重 0.77 的主导模态，
    # 便于展示分类头与分位数残差头的联动）。
    c=next(cc for cc in cases('rounD') if cc['ego']==531)
    modes=c['predictions']['535']
    T=len(modes[0]['xy'])
    for i,m in enumerate(modes):
        q=np.asarray(m['xy'],dtype=float)
        # 分位数残差头的效果：区间半宽随时域增长（匀速基线 + 有界残差，
        # 示意用 sigma·sqrt(t/T) 近似），画成色带叠在模态均值轨迹下面。
        hw=float(m['sigma'])*np.sqrt(np.arange(1,T+1)/float(T))
        tang=np.zeros_like(q)
        tang[1:-1]=q[2:]-q[:-2];tang[0]=q[1]-q[0];tang[-1]=q[-1]-q[-2]
        nrm=np.linalg.norm(tang,axis=1,keepdims=True);nrm[nrm<1e-9]=1.0
        perp=np.stack([-tang[:,1],tang[:,0]],axis=1)/nrm
        left=q+perp*hw[:,None];right=q-perp*hw[:,None]
        poly=np.vstack([left,right[::-1]])
        a.fill(poly[:,0],poly[:,1],color=TRACK[i],alpha=.18,lw=0,zorder=1)
        a.plot(q[:,0],q[:,1],c=TRACK[i],lw=.8+3*m['prob'],zorder=2)
    a.set_axis_off()
    p.text(87.3,45.0,'线宽 ∝ 模态权重（分类头）',7.6)
    p.text(87.3,46.5,'色带宽 ∝ 位置分位数残差（分位数头，示意）',7.6)
    publish(p.fig,'QTP模型框架')
def kg_plate():
    p=Plate(48)
    p.group(1,.6,98,13.9,'输入    连续时刻的场景关系图（节点与边为示意）','#edf3e3')
    for j,l in enumerate(['前一帧','当前帧','边的语义']):
        x=3.2+32*j;p.rect(x,3.7,29.3,8.5);p.text(x+14.6,13.3,l,9.5)
        if j<2:
            p.snap(x+.7,4.6,14.7,6.5,j+1);p.graph(x+22.3,8,1.04,j==1)
        else:
            p.car(x+4.8,8,BLUE,scale=.98);p.car(x+24,8,'#b98a42',scale=.98)
            p.route((x+7.3,8),(x+21.5,8));p.text(x+14.4,5.8,'相对方向',8.7);p.text(x+14.4,10.2,'车道带 · 面间距',8.5)
    p.group(1,16.5,48.3,16.7,'A   事件驱动的预算更新','#fff5db')
    p.group(50.7,16.5,48.3,16.7,'B   制动边界检验','#fff5db')
    p.route((23.7,14.5),(23.7,16.5));p.route((82.2,14.5),(82.2,16.5))
    p.block(3.3,21,10.6,4.4,'快照差分',SKY);p.block(17,21,12.5,4.4,'带类型事件',SKY);p.block(33,21,13.5,4.4,'加权强度 I',SKY)
    p.route((13.9,23.2),(17,23.2));p.route((29.5,23.2),(33,23.2))
    p.text(3.4,27.8,'拓扑、关系、遮挡、预测残差',9,ha='left')
    p.text(3.4,30.9,'同帧同类去重',9,ha='left')
    p.block(28.5,27.5,18,4.25,'一阶收紧与回弹',SAND);p.route((39.7,25.4),(39.7,27.5))
    p.block(53,21,12.1,4.4,'冲突边筛选',SKY);p.block(68,21,12.5,4.4,'车道感知距离',SKY,9.8);p.block(83.5,21,12.8,4.4,'边界越界',SKY)
    p.route((65.1,23.2),(68,23.2));p.route((80.5,23.2),(83.5,23.2))
    p.text(53.2,28.3,'制动距离',9.5,ha='left');p.text(53.2,31,r'$d_{\rm LRP}=v\,t_{\rm delay}+v^2/(2a_{\max})$',10.5,ha='left')
    p.block(78.5,27.5,17.8,4.25,'窗口内持续越界',SAND);p.route((89.8,25.4),(89.8,27.5))
    p.group(1,35.3,98,12,'输出    两条通道进入同一动作条件求解器','#eef3f6')
    p.block(4,39.3,21.4,4.8,'风险预算 '+r'$\varepsilon_{\rm policy}(t)$',MINT)
    p.block(29,39.3,19,4.8,'动作风险阈值',SAND)
    p.block(54,39.3,17,4.8,'保持动作门控',SAND)
    p.block(75.8,39.3,20.5,4.8,'边界否决信号',MINT)
    p.route((36,31.75),(36,38.8),(24.5,38.8),(24.5,39.3))
    p.route((88,31.75),(88,39.3))
    p.route((25.4,41.7),(29,41.7));p.route((75.8,41.7),(71,41.7))
    p.text(50,46,'求解器按保持、舒适、紧急动作的优先顺序判定相态',9.9,weight='bold')
    publish(p.fig,'时序知识图谱框架')
def overall_plate():
    p=Plate(54)
    p.group(1,.7,67.7,16.2,'a   总体计算流程','white')
    p.group(70.1,.7,28.8,16.2,'b   知识图谱的两条通道','#f6f6ef')
    p.block(3,5.2,11.5,5,'轨迹与\n道路几何',MINT)
    p.block(17.1,5.2,12,5,'QTP\n多模态预测',SKY)
    p.block(31.7,5.2,11.5,5,'逐步共形\n区域校准',SKY)
    p.block(46,5.2,20.7,5,'动作条件求解器\n'+r'$P_{\rm hit}(u)\leq\varepsilon_{\rm eff}$',SAND)
    for l,r in [(14.5,17.1),(29.1,31.7),(43.2,46)]:p.route((l,7.7),(r,7.7))
    p.block(3,12.3,25,3.15,'车辆能力 · 摩擦约束 · 离散动作库','#f3eee5',9.6)
    p.route((28,13.9),(51,13.9),(51,10.2))
    p.block(72,4.8,12.7,3.75,'快照差分',MINT)
    p.block(72,10.5,12.7,3.75,'语义边距离',MINT)
    p.block(87,4.8,10.1,3.75,'预算更新',SAND,9.7);p.block(87,10.5,10.1,3.75,'安全否决',SAND,9.7)
    p.route((84.7,6.65),(87,6.65));p.route((84.7,12.35),(87,12.35))
    p.route((92,8.55),(92,9.5),(69.4,9.5),(69.4,7.7),(66.7,7.7))
    p.route((92,14.25),(92,15.5),(69.4,15.5),(69.4,9.5))
    p.group(1,18.7,98,18.2,'c   同一环岛案例中，哪些动作仍满足预算？   rounD · 录像 04 · 主车 531','white')
    c=next(c for c in cases('rounD') if c['ego']==531)
    for i,act in enumerate(c['actions']):
        x=3.6+i*32.3
        a=p.inset(x,22.4,20.2,10.5);map_scene(a,'rounD',c,act,ids=False)
        p.text(x+21,23.1,f"{act['t_s']:.2f} s",10.6,ha='left',weight='bold')
        p.text(x+21,26.45,PHASE[act['phase']],11.1,ha='left',weight='bold',color=RED if i==2 else BLUE)
        p.text(x+21,29.7,"舒适 %d/%d"%(act['n_certifiable_uc'],act['n_uc']),9,ha='left')
        p.text(x+21,32.1,"紧急 %d/%d"%(act['n_certifiable_ue'],act['n_ue']),9,ha='left')
        if i<2:p.route((x+28.7,27.5),(x+31.3,27.5),c=BLUE,lw=2)
    p.text(4,35.4,'绿线与红线分别表示达标和超限的自车机动；分数表示达标动作数 / 该层动作数。',9.15,ha='left')
    p.group(1,38.4,64,15,'d   时间风险与干预时刻','white')
    a=p.inset(7,42.1,54,6.6);s=c['series'];t=np.array([x['t_s'] for x in s])
    prob=[x['p_hit0'] for x in s];a.fill_between(t,0,prob,color='#c8dbe5');a.plot(t,prob,color=BLUE,lw=1.25)
    a.plot(t,[x['epsilon_eff'] for x in s],color=RED,lw=.95,ls='--')
    AC_COL,AE_COL='#148267','#7a5ea8'
    a.plot(t,[x['a_c'] for x in s],color=AC_COL,lw=1.0,ls='-.')
    a.plot(t,[x['a_e'] for x in s],color=AE_COL,lw=1.0,ls=(0,(1,1)))
    for v in c['actions']:
        a.axvline(v['t_s'],ls=':',color='#60686b',lw=.9);a.scatter(v['t_s'],v['p_hit0'],c=BLUE,s=17,zorder=5)
    a.set(xlim=(t.min(),t.max()),ylim=(0,1.06),yticks=[0,.5,1]);a.tick_params(labelsize=7.7,pad=1)
    a.set_ylabel('概率 / 可证比例',fontsize=7.6,labelpad=1)
    S.tidy(a)
    p.text(34,50.8,'横轴 时间 / s     实线 保持动作风险 $P_{\\rm hit0}$'
                  '     虚线 有效预算 $\\varepsilon_{\\rm eff}$',7.3)
    p.text(34,52.4,'点划 舒适动作可证比例 $A_c$'
                  '     点线 紧急动作可证比例 $A_e$',7.3)
    p.group(66.5,38.4,32.5,15,'e   决策与执行验证','#f7f6f1')
    p.block(68.3,42,12.5,4.6,'按相态选择\n候选机动',SAND,9.8)
    p.block(84.1,42,12.8,4.6,'MPC 跟踪\n与安全监控',SKY,9.8)
    p.route((80.8,44.3),(84.1,44.3));p.text(82.6,50,'输出控制量，滚动更新车辆状态',9.7)
    p.route((57,16.9),(57,18.7));p.route((84,36.9),(84,38.4))
    publish(p.fig,'研究总体框架')

if __name__=="__main__":
    for ds in ("highD","inD","rounD","exiD"):
        scenario(ds)
    qtp_plate()
    kg_plate()
    overall_plate()
