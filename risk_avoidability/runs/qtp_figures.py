"""Publication plots from paired predictions, seed runs, and held-out risk scores."""
from pathlib import Path
import json
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.patches import Rectangle
from sklearn.metrics import roc_curve,roc_auc_score,confusion_matrix,average_precision_score
import fitz

R=Path("runs/qtp_study")
D=R/"figures"
D.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":13,"axes.unicode_minus":False,
    "pdf.fonttype":42,"svg.fonttype":"none","axes.edgecolor":"#D5DFE7","axes.labelcolor":"#37536A",
    "xtick.color":"#48647B","ytick.color":"#48647B","axes.spines.right":False,"axes.spines.top":False,
    "xtick.major.size":0,"ytick.major.size":0,"text.color":"#132D45"})
navy,blue,teal,rust,muted,light="#132D45","#426BA1","#008578","#B55724","#516B80","#EBF1F5"
domains=["inD","rounD","highD","exiD"]
dscolors=[rust,teal,blue,"#836DAD"]
seeds=[37,73,109]
z=dict(np.load(R/"trajectories.npz"))
ids=z["ids"].astype(int)
ix=np.arange(len(ids))
groups=[ix[ids[:,0]==j] for j in range(4)]
t=np.arange(1,16)*.2
data={}
for key,prob in [("base","bp"),("motion","mp")]:
    d=np.linalg.norm(z[key]-z["gt"][:,None],axis=-1)
    a=d.mean(2)
    best=a.argmin(1)
    top=z[prob][:,:8].argmax(1)
    data[key]=dict(minADE=a.min(1),top1=a[ix,top],fde=d[ix,best,-1],minFDE=d[:,:,-1].min(1),
                   miss=(d[ix,best,-1]>2).astype(float),any_miss=(d[:,:,-1].min(1)>2).astype(float),
                   unknown=z[prob][:,-1],curve=d[ix,top],path=z[key][ix,top])
b,m=data["base"],data["motion"]


def table(name,header,rows):
    with (R/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as fp:
        out=csv.writer(fp)
        out.writerow(header)
        out.writerows(rows)


def page(n,title,sub):
    fig=plt.figure(figsize=(16,9.6))
    fig.text(.046,.935,title,size=26,weight="bold",va="center")
    fig.text(.047,.875,sub,color=muted,size=14)
    fig.text(.957,.937,f"QTP    /    {n:02d}",ha="right",color=teal,weight="bold",size=14)
    fig.add_artist(Line2D([.046,.955],[.848,.848],color="#B6C8D1",lw=1))
    return fig


def note(fig,txt):
    fig.add_artist(Rectangle((.045,.034),.91,.069,transform=fig.transFigure,fc="#EFF5F7",ec="none"))
    fig.text(.06,.068,txt,size=12.2,color=navy,va="center")


def panel(fig,pos,title):
    ax=fig.add_axes(pos)
    ax.set_title(title,loc="left",fontsize=16,pad=18,fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=light,lw=1.1)
    return ax


def save(fig,name):
    for ext in ["pdf","svg","png"]:
        fig.savefig(D/(name+"."+ext),dpi=200)
    plt.close(fig)


def legend(fig,items,y):
    handles=[Line2D([0],[0],color=c,lw=3,ls=ls) for _,c,ls in items]
    fig.legend(handles,[k for k,_,_ in items],loc="center",bbox_to_anchor=(.5,y),
               ncol=len(items),frameon=False,fontsize=13,columnspacing=2.6)


def estimates():
    metrics=["minADE","top1","fde","miss","minFDE","any_miss","unknown"]
    rows=[]
    for name,g in zip(domains+["all"],groups+[ix]):
        for k,model in data.items():
            rows.append([name,k,len(g),*[model[x][g].mean() for x in metrics]])
    table("prediction",["dataset","model","n",*metrics],rows)
    rng=np.random.default_rng(20261214)
    # Re-sample recordings inside each domain, keeping every paired window together.
    weights=np.concatenate([rng.multinomial(4,[.25]*4,size=5000) for _ in groups],axis=1)
    chunks=[g[ids[g,1]==r] for g in groups for r in np.unique(ids[g,1])]
    result=[]
    for key in metrics[:6]:
        delta=m[key]-b[key]
        boot=weights@np.array([delta[g].sum() for g in chunks])/(weights@np.array(list(map(len,chunks))))
        result.append([key,delta.mean(),*np.quantile(boot,[.025,.975]),sum(delta[g].mean()<0 for g in chunks)])
    table("paired_intervals",["metric","motion_minus_v2","low","high","improved_recordings"],result)
    table("per_recording",["dataset","file","n","base_minADE","motion_minADE","base_top1","motion_top1"],
          [[domains[ids[g[0],0]],ids[g[0],2],len(g),*[v[k][g].mean() for k in ("minADE","top1") for v in (b,m)]] for g in chunks])
    print(result,flush=True)


def performance():
    fig=page(2,"四类场景的轨迹预测误差均下降","固定 8 条候选，使用同一批 6,219 个窗口。历史为 20 个连续原始帧，未来为 15 步，每步 0.2 秒。")
    legend(fig,[("QTP v2",blue,"-"),("运动条件细化",teal,"-")],.807)
    for j,(key,title) in enumerate([("minADE","最优候选平均误差  /  m"),("top1","最高概率轨迹平均误差  /  m")]):
        ax=panel(fig,[.104+.47*j,.51,.348,.218],title)
        ax.grid(False)
        ax.grid(axis="x",color=light)
        lim=.74 if j==0 else 1.95
        for i,g in enumerate(groups):
            low,high=m[key][g].mean(),b[key][g].mean()
            ax.plot([low,high],[i,i],lw=4,color="#CAD8E2")
            for val,clr,off in [(low,teal,-1),(high,blue,1)]:
                ax.scatter(val,i,s=87,color=clr,zorder=4)
                ax.text(val+off*lim*.032,i,f"{val:.3f}",ha="left" if off>0 else "right",va="center",size=11.5,color=clr)
        ax.set(yticks=range(4),yticklabels=domains,ylim=(3.5,-.5),xlim=(-lim*.095,lim))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.spines["left"].set_visible(False)
    ax=panel(fig,[.104,.198,.348,.197],"最高概率轨迹的逐时位置误差  /  m")
    for v,clr in [(b,blue),(m,teal)]:
        vals=v["curve"].mean(0)
        ax.plot(t,vals,color=clr,lw=3,marker="o",ms=4)
        ax.text(3.08,vals[-1],f"{vals[-1]:.2f}",va="center",color=clr,weight="bold")
    ax.set(xlim=(0,3.55),ylim=(0,2.9),xlabel="预测时间 / s",xticks=[0,1,2,3])
    ax=panel(fig,[.574,.198,.348,.197],"最优 ADE 候选的终点超 2 m 比例")
    for i,(v,clr) in enumerate([(b,blue),(m,teal)]):
        vals=np.array([v["miss"][g].mean() for g in groups+[ix]])
        bars=ax.bar(np.arange(5)+(i-.5)*.37,vals,width=.34,color=clr)
        ax.bar_label(bars,labels=[f"{x:.1%}" for x in vals],padding=3,color=clr,size=10)
    ax.set(xticks=np.arange(5),xticklabels=domains+["合并"],ylim=(0,.39))
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    note(fig,"合并样本的 minADE 由 0.385 m 降到 0.260 m，Top-1 ADE 由 0.955 m 降到 0.521 m。独立选取终点最近候选时，minFDE 由 0.977 m 降到 0.730 m。")
    save(fig,"02_prediction")


def cases():
    fig=page(3,"同一段历史下，哪条候选最接近实际轨迹？","将局部坐标旋转至当前行进方向，横纵轴等比例。实线和虚线显示模型各自评分最高的轨迹，浅绿色为新版其余候选。")
    legend(fig,[("历史",muted,"-"),("真实未来",navy,"-"),("QTP v2",blue,"--"),("运动条件细化",teal,"-")],.801)
    rows=[]
    for j,(di,direction) in enumerate([(0,1),(1,1),(0,-1),(1,-1)]):
        change=(b["top1"]-m["top1"])*direction
        pool=ix[(ids[:,0]==di)&(z["label"]>0)&(np.linalg.norm(z["gt"][:,-1],axis=-1)>5)&(change>0)]
        k=pool[np.argsort(change[pool])[int(.90*len(pool))]]
        ds,_,rec,ego,frame,_=ids[k]
        x=.079+.467*(j%2)
        y=.497-.343*(j//2)
        ax=fig.add_axes([x,y,.377,.202])
        theta=np.arctan2(*z["cv"][k,-1,::-1])
        rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        def draw(p,clr,lw,ls="-",alpha=1,mark=False):
            pts=p@rot
            ax.plot(*pts.T,color=clr,lw=lw,ls=ls,alpha=alpha)
            if mark:
                ax.scatter(*pts[-1],color=clr,s=33,zorder=4)
        for tr in z["motion"][k]:
            draw(np.vstack([[0,0],tr]),"#85C9BE",1.25,alpha=.75)
        draw(z["hist"][k,z["valid"][k]],muted,3)
        for tr,c,w,ls in [(z["gt"],navy,3.8,"-"),(b["path"],blue,2.5,"--"),(m["path"],teal,2.4,"-")]:
            draw(np.vstack([[0,0],tr[k]]),c,w,ls,mark=True)
        ax.scatter(0,0,fc="white",ec=navy,s=58,zorder=6,lw=2)
        ax.set_aspect("equal",adjustable="datalim")
        ax.grid(color=light)
        ax.set_ylabel("横向 / m",size=11)
        ax.tick_params(labelsize=10)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        fig.text(x,y+.241,f"{domains[di]}    录像 {rec}  ·  车辆 {ego}  ·  帧 {frame}",size=13,weight="bold")
        fig.text(x+.379,y+.241,f'{b["top1"][k]:.2f} → {m["top1"][k]:.2f} m',ha="right",size=14,weight="bold",color=teal if direction>0 else rust)
        rows.append([k,domains[di],rec,ego,frame,b["top1"][k],m["top1"][k]])
    table("case_index",["row","dataset","recording","ego","frame","base_ADE","motion_ADE"],rows)
    note(fig,"横轴为纵向位移（m）。在非稳态且未来位移超过 5 m 的样本中，分别取误差改善和退化幅度约第 90 百分位的案例。上排改善，下排退化。")
    save(fig,"03_trajectories")


def uncertainty():
    fig=page(4,"位置区间覆盖和模态外概率需要分别检查","左图使用 1,399 个校准留出样本。中图和右图使用 6,219 个预测测试样本。五类运动标签由相对恒速终点的偏移得到。")
    ax=panel(fig,[.087,.29,.23,.42],"逐时边缘覆盖率")
    coverage=[[.9585,.9406,.9382,.9327,.9446],[.9657,.9464,.9602,.9567,.9576]]
    ax.axvline(.95,color=rust,ls="--",lw=1.6)
    for i,(vals,c,name) in enumerate(zip(coverage,[blue,teal],["QTP v2","运动条件细化"])):
        ax.scatter(vals,np.arange(5)+(i-.5)*.27,color=c,s=72,label=name)
    ax.set(yticks=range(5),yticklabels=domains+["合并"],ylim=(4.5,-.5),xlim=(.928,.972))
    ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.12),fontsize=11,ncol=2)
    ax=panel(fig,[.385,.29,.205,.42],"未知概率与实际漏覆盖")
    ax.set(ylim=(0,.165),xticks=[0,1],xticklabels=["QTP v2","新版"])
    for i,(key,name,c) in enumerate([("unknown","平均未知概率",blue),("any_miss","8 条终点均超 2 m",rust)]):
        vals=[v[key].mean() for v in (b,m)]
        bars=ax.bar(np.arange(2)+(i-.5)*.39,vals,width=.36,color=c,label=name)
        ax.bar_label(bars,labels=[f"{x:.2%}" for x in vals],padding=6,size=11)
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.12),fontsize=11)
    ax=panel(fig,[.696,.29,.252,.42],"运动趋势分类  /  行归一化")
    cm=confusion_matrix(z["label"],z["behavior"].argmax(1))
    cmn=cm/cm.sum(1,keepdims=True)
    labels=["稳态","纵正","纵负","横正","横负"]
    table("motion_confusion",["true_vs_pred",*labels],[[name,*row] for name,row in zip(labels,cm)])
    ax.grid(False)
    ax.imshow(cmn,cmap="GnBu",vmin=0,vmax=1,aspect="auto")
    for i,j in np.ndindex(cm.shape):
        ax.text(j,i,f"{cmn[i,j]:.0%}",va="center",ha="center",color="white" if cmn[i,j]>.56 else navy,size=11)
    ax.set(xticks=range(5),yticks=range(5),xticklabels=labels,yticklabels=labels,xlabel="预测类别",ylabel="真实类别")
    fig.text(.68,.17,f"准确率 {np.trace(cm)/cm.sum():.1%}    宏平均召回率 {np.diag(cmn).mean():.1%}",size=12)
    note(fig,"新版 95% 区域的实测边缘覆盖率为 95.76%。未知项平均只给出 2.51%，而实际终点全漏比例为 9.07%。两者差距会影响模态外风险估计。")
    save(fig,"04_uncertainty")



def ablation():
    variants=["full","no_motion","no_ranking","no_behavior","no_attention"]
    names=["完整模型","去运动特征","去排序损失","去趋势分支","去模态注意力"]
    metrics=["minADE","top1_ADE","FDE_at_minADE","miss_at_2m"]
    trials=[[json.loads((R/f"{v}_{seed}.json").read_text()) for seed in seeds] for v in variants]
    results=np.array([[[r["test"][metric] for metric in metrics] for r in group] for group in trials])
    table("ablation",["configuration","seed","epoch",*metrics],
          [[r["variant"],r["seed"],r["epoch"],*[r["test"][k] for k in metrics]] for group in trials for r in group])
    table("ablation_summary",["configuration",*[f"{s}_{k}" for s in ("mean","sd") for k in metrics]],
          [[v,*a.mean(0),*a.std(0,ddof=1)] for v,a in zip(variants,results)])
    fig=page(5,"多尺度运动特征贡献最大，排序损失主要改善首选轨迹","冻结相同的 QTP v2，每组重新训练细化器 45 轮。三次训练使用种子 37、73、109，验证集选轮次，图中均值来自三次独立训练。")
    for j,(title,lims) in enumerate([("最优候选平均误差  /  m",(.23,.443)),("最高概率轨迹平均误差  /  m",(.448,.99))]):
        ax=panel(fig,[.149+.466*j,.423,.305,.312],title)
        ax.grid(False)
        ax.grid(axis="x",color=light)
        ax.spines["left"].set_visible(False)
        for i,arr in enumerate(results[:,:,j]):
            c=teal if i==0 else rust if i==1 else blue
            ax.plot([arr.min(),arr.max()],[i,i],lw=2,color=c)
            ax.scatter(arr,np.arange(-1,2)*.13+i,ec=c,fc="white",s=48,zorder=4)
            ax.scatter(arr.mean(),i,marker="D",color=c,s=44,zorder=5)
            ax.text(arr.max()+.05*(lims[1]-lims[0]),i,f"{arr.mean():.3f}",va="center",color=c,size=12,weight="bold")
        ax.axvline(results[0,:,j].mean(),ls="--",lw=1.2,color=teal,alpha=.6)
        ax.set(yticks=range(5),yticklabels=names,ylim=(4.5,-.5),xlim=lims)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.text(.05,.332,"验证集收敛曲线",weight="bold",size=15)
    fig.text(.05,.285,"完整模型 · 三次训练",size=12,color=muted)
    fig.text(.05,.238,"菱形为均值，圆点为各次结果",size=11,color=muted)
    for j,l in enumerate(["minADE / m","Top-1 ADE / m"]):
        ax=fig.add_axes([.30+.35*j,.19,.285,.145])
        for row,c in zip(trials[0],[blue,teal,rust]):
            a=np.array(row["validation"])
            ax.plot(a[:,0],a[:,j+1],lw=1.7,color=c)
            ax.scatter(row["epoch"],a[row["epoch"]-1,j+1],s=25,color=c)
        ax.set(xlabel="训练轮次",ylabel=l,xticks=[1,15,30,45])
        ax.tick_params(labelsize=10)
        ax.grid(color=light)
    note(fig,"去掉模态自注意力后，三次训练的平均 minADE 低了 0.007 m。去掉趋势分支的均值接近完整模型。两项的独立收益都需要更多种子验证。")
    save(fig,"05_ablation")


def recalibration():
    report=json.loads((R/"unknown_calibration_experiment.json").read_text())
    raw=m["unknown"].astype(float).clip(1e-9,1-1e-9)
    calibrated=1/(1+np.exp(-report["slope"]*np.log(raw/(1-raw))-report["intercept"]))
    fig=page(6,"概率再校准改善了整体误差，在高速场景出现反向变化","用验证录像的 3,019 个样本拟合一组逻辑回归参数，再对固定测试集评估。事件定义为全部 8 条候选的终点与真值相距超过 2 m。")
    ax=panel(fig,[.094,.305,.404,.403],"各场景的平均未知概率与实际漏覆盖率")
    for i,(k,c,label) in enumerate([("raw",blue,"原模型"),("corrected",teal,"再校准"),("target",rust,"实测")]):
        vals=[report[d][k] for d in domains+["all"]]
        ax.bar(np.arange(5)+.245*(i-1),vals,width=.226,color=c,label=label)
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.set(xticks=range(5),xticklabels=domains+["合并"],ylim=(0,.217))
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.11),frameon=False,ncol=3,fontsize=11)
    ax=panel(fig,[.583,.305,.345,.403],"预测概率与观察频率")
    ax.plot([0,.64],[0,.64],color=muted,ls="--",lw=1.2)
    bins=np.array([0,.01,.03,.05,.1,.2,.3,.45,.6,1.0001])
    rows=[]
    for probs,c,k in [(raw,blue,"原模型"),(calibrated,teal,"再校准")]:
        points=[]
        for left,right in zip(bins,bins[1:]):
            g=(probs>=left)&(probs<right)
            if not g.any():
                continue
            x,y=probs[g].mean(),m["any_miss"][g].mean()
            rows.append([k,left,right,g.sum(),x,y])
            if g.sum()>=30:
                points.append([x,y])
        ax.plot(*zip(*points),marker="o",color=c,lw=2.5,ms=7)
    table("reliability",["model","lower","upper","n","probability","observed"],rows)
    ax.set(xlim=(0,.62),ylim=(0,.67),xlabel="分箱平均概率",ylabel="分箱实测频率")
    for axis in (ax.xaxis,ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1,0))
    fig.text(.58,.182,"虚线为理想校准，图中仅保留至少 30 个样本的分箱。",color=muted,size=11)
    note(fig,"整体 Brier 分数由 0.0785 降至 0.0692，越低越好。highD 和 exiD 的分数略升。再校准只用于诊断，后续风险实验使用原权重输出。")
    save(fig,"06_recalibration")


def evaluate_risk():
    rows=[]
    for path in sorted(R.glob("risk_*_[0-9]*.csv")):
        with path.open() as f:
            rows.extend(csv.DictReader(f))
    assert len(list(R.glob("risk_*_[0-9]*.csv")))==48, "still awaiting recording files"
    table("risk_frames",list(rows[0]),[list(r.values()) for r in rows])
    analyzed=[r for r in rows if r["base_phase"]]
    print("risk frames, windows, phase changes",len(rows),len(analyzed),
          sum(r["base_phase"]!=r["motion_phase"] for r in analyzed))
    variants=["ttc","base","motion"]
    summary=[]
    roc_values={}
    for ds in domains:
        items=[r for r in rows if r["dataset"]==ds]
        y=np.array([int(r["haz"]) for r in items])
        rec=np.array([int(r["recording"]) for r in items])
        for name in variants:
            x=np.array([float(r[name]) for r in items])
            fp,tp,threshold=roc_curve(y,x,drop_intermediate=False)
            roc_values[ds,name]=(fp,tp)
            j=np.flatnonzero(fp<=.10)[-1]
            # Leave each recording out when selecting a score cutoff for transfer.
            alarms=np.zeros(len(y),dtype=bool)
            for rid in np.unique(rec):
                neg=np.sort(x[(rec!=rid)&(y==0)])[::-1]
                cutoff=np.nextafter(neg[int(.10*len(neg))],np.inf)
                alarms[rec==rid]=x[rec==rid]>=cutoff
            summary.append([ds,name,len(items),y.sum(),len(np.unique(rec)),roc_auc_score(y,x),
                            average_precision_score(y,x),fp[j],tp[j],alarms[y==0].mean(),alarms[y==1].mean()])
    table("risk_metrics",["dataset","method","n","positive","recordings","AUC","AP","FPR_at10","TPR_at10",
                          "heldout_FPR","heldout_TPR"],summary)
    a=np.array([r[5:] for r in summary]).reshape(4,3,6)
    print("macro ROC,AP,FPR,TPR,FPR(out),TPR(out)",a.mean(0),flush=True)
    cset=[muted,blue,teal]
    fig=page(7,"轨迹误差下降后，保持动作风险能否更好地识别冲突？",
             f"几何预筛后按固定间隔抽样，覆盖 48 段录像、{len(analyzed)} 个车辆窗口、{len(rows):,} 个时刻，含 {sum(int(r['haz']) for r in rows)} 个冲突代理阳性。两版模型分别进行 95% 共形校准。")
    legend(fig,[("二维 TTC",muted,"--"),("QTP v2 + 风险求解",blue,"-"),("新版 QTP + 风险求解",teal,"-")],.797)
    for i,ds in enumerate(domains):
        ax=panel(fig,[.082+i*.224,.475,.174,.219],ds)
        for j,key in enumerate(variants):
            fp,tp=roc_values[ds,key]
            ax.step(fp,tp,where="post",color=cset[j],ls="--" if j==0 else "-",lw=1.9)
        ax.plot([0,1],[0,1],":",color="#9DB0BA")
        ax.axvline(.1,color=rust,ls=":",lw=1.3)
        ax.set(xticks=[0,.5,1],yticks=[0,.5,1],xlim=(-.012,1.015),ylim=(-.015,1.025),xlabel="误报率")
        if i==0:
            ax.set_ylabel("检出率")
        ax.tick_params(labelsize=10)
    fig.text(.055,.345,"四数据集等权平均",weight="bold",size=15)
    headers=["方法","ROC AUC","平均精度 AP","检出率 @ 误报 ≤10%","留一录像误报率","留一录像检出率"]
    xs=[.056,.259,.394,.566,.744,.888]
    for x,txt in zip(xs,headers):
        fig.text(x,.296,txt,ha="left" if x==xs[0] else "center",color=muted,size=11)
    for j,title in enumerate(["二维 TTC","QTP v2","新版 QTP"]):
        vals=a.mean(0)[j]
        for x,txt in zip(xs,[title,f"{vals[0]:.3f}",f"{vals[1]:.3f}",*[f"{vals[p]:.1%}" for p in [3,4,5]]]):
            fig.text(x,.248-.046*j,txt,ha="left" if x==xs[0] else "center",color=cset[j],size=13,weight="bold")
    note(fig,"橙线标出 10% 误报率。同样本 ROC 工作点用于描述性比较。留一录像时，阈值由同一数据集的其他录像确定。标签来自未来间距与所需减速度。")
    save(fig,"07_risk")
    return rows,summary

def risk_cci(rows,summary):
    # AUC = P(score_positive>score_negative) + 0.5 P(tie).
    # Collapse all frame pairs by recording first for fast cluster bootstrapping.
    rng=np.random.default_rng(154)
    draws=[]
    stats=[]
    for ds in domains:
        group=[r for r in rows if r["dataset"]==ds]
        rec,codes=np.unique([r["recording"] for r in group],return_inverse=True)
        n=len(rec)
        y=np.array([int(r["haz"]) for r in group],bool)
        w=rng.multinomial(n,[1/n]*n,size=5000)
        denominator=(w@np.bincount(codes[y],minlength=n))*(w@np.bincount(codes[~y],minlength=n))
        pair=codes[y,None]*n+codes[None,~y]
        def win_matrix(name):
            a=np.array([float(r[name]) for r in group])
            d=a[y,None]-a[None,~y]
            return np.bincount(pair.ravel(),weights=((d>0)+.5*(d==0)).ravel(),minlength=n*n).reshape(n,n)
        delta=win_matrix("motion")-win_matrix("base")
        ok=denominator>0
        boot=np.full(len(w),np.nan)
        boot[ok]=((w[ok]@delta)*w[ok]).sum(1)/denominator[ok]
        draws.append(boot)
        stats.append([ds,delta.sum()/(y.sum()*(~y).sum()),*np.nanquantile(boot,[.025,.975]),int(ok.sum())])
    macro=np.array(draws).mean(0)
    stats.append(["macro",np.mean([r[1] for r in stats]),*np.nanquantile(macro,[.025,.975]),int(np.isfinite(macro).sum())])
    assert abs(stats[-1][1] - np.mean([r[5] for r in summary if r[1]=="motion"])+np.mean([r[5] for r in summary if r[1]=="base"]))<1e-8
    table("risk_auc_intervals",["dataset","delta_AUC","low","high","valid_bootstrap"],stats)
    print("risk CI",stats,flush=True)
    fig=page(8,"风险识别的收益随场景变化，宏平均差异仍有不确定性","每个数据集内以整段录像为单位做 5,000 次配对重采样。每个窗口首个有效时刻另运行两遍完整动作求解器，比较预测器切换前后的相态。")
    ax=panel(fig,[.107,.307,.36,.417],"新版相对 QTP v2 的 AUC 变化与 95% 区间")
    ax.axvline(0,ls="--",lw=1.4,color=muted)
    for i,(_,d,l,h,_) in enumerate(stats):
        c=teal if d>=0 else rust
        ax.plot([l,h],[i,i],color=c,lw=2.6)
        ax.scatter(d,i,fc=c,ec="white",s=100,zorder=4)
        ax.text(d,i-.21,f"{d:+.3f}",color=c,ha="center",size=11)
    ax.set(yticks=range(5),yticklabels=domains+["等权平均"],ylim=(4.5,-.65),xlabel="AUC 差值，正数表示新版更高")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax=panel(fig,[.602,.307,.325,.417],"同一时刻两版模型的相态判定  /  个")
    phases=["safe","warning","danger","occurrence","impact"]
    names=["安全","预警","危险","不可规避","已接触"]
    selected=[r for r in rows if r["base_phase"]]
    cm=confusion_matrix([r["base_phase"] for r in selected],[r["motion_phase"] for r in selected],labels=phases)
    assert cm.sum()==len(selected)
    table("phase_pairs",["base_vs_motion",*phases],[[k,*row] for k,row in zip(phases,cm)])
    ax.grid(False)
    ax.imshow(np.log1p(cm),cmap="GnBu",aspect="auto")
    for i,j in np.ndindex(cm.shape):
        ax.text(j,i,int(cm[i,j]),color="white" if cm[i,j]>20 else navy if cm[i,j] else "#93A8B1",ha="center",va="center",size=14)
    ax.set(xticks=range(5),yticks=range(5),xticklabels=names,yticklabels=names,xlabel="新版 QTP",ylabel="QTP v2")
    ax.tick_params(labelsize=11)
    fig.text(.105,.177,f"宏平均差值 {stats[-1][1]:+.4f}，95% 区间 [{stats[-1][2]:+.4f}, {stats[-1][3]:+.4f}]。",size=12)
    fig.text(.59,.177,f"共 {cm.sum()} 个时刻，其中 {cm.trace()} 个一致，{cm.sum()-cm.trace()} 个发生变化。",size=12)
    note(fig,"相态变化反映模型判断差异。“不可规避”指当前动作库内没有达标动作。“已接触”由几何判定。录像未提供替代动作的实车结局。")
    save(fig,"08_risk_uncertainty")


def methods():
    fig=page(9,"实验设置与结果解读","QTP v2 和新版模型采用相同的历史长度、坐标转换、预测步长与候选数量。录像编号沿用项目逻辑编号，highD 实际文件号加 1。")
    sections=[
    ("训练与选模",["训练录像 0–5 共 18,144 个样本，验证录像 6–7 共 3,019 个。主结果固定使用已保存的新版权重。","消融重新初始化细化器，三个种子分别按验证集 minADE + 0.25 × Top-1 ADE 选轮次。"]),
    ("轨迹误差",["测试录像 12–15 含 16 段录像。20 帧以 25 Hz 连续采样，首尾相隔 0.76 秒。第 2 页按样本等权汇总。","分域按录像配对重采样后，minADE 差值为 −0.125 m，95% 区间为 [−0.135, −0.114] m。"]),
    ("校准与留出",["共形校准使用 8–11 号可用录像，共 2,795 个样本，highD 的 11 号轨迹文件缺失。覆盖评估使用 18–19 号。","第 6 页用验证集拟合未知概率的逻辑校准，验证集也参与选轮次。第 7–8 页使用原模型未知概率。"]),
    ("风险识别",["按项目 labels_pred 记录从每个车辆窗口的首帧起，每隔 20 条标签取一帧。60 m 内最多取 5 名邻车。","未来 3 秒内车间距小于 1 m 或所需减速度超过 3 m/s² 时标为阳性。重复时刻可属于同一次冲突。"]),
    ("评估边界",["预测表统计局部坐标下的模型输出，风险端使用正式推理接口、速度限制、共形校准及可达集模态外风险。","风险得分取保持动作的接触概率。每窗首个有效时刻核对完整求解器结果。风险评测用帧级代理标签。"]),
    ("容量与耗时",["参数量从 539,875 增加至 842,289。本机 CPU 四线程单窗口前向从 3.74 ms 增至 5.96 ms。","合成输入采用 20 帧、16 个节点，预热后计时 30 次。耗时范围仅覆盖模型前向。"])]
    for i,(title,lines) in enumerate(sections):
        y=.785-.115*i
        fig.text(.056,y,title,size=15,weight="bold",color=teal,va="top")
        for j,txt in enumerate(lines):
            fig.text(.218,y-.04*j,txt,size=12.25,va="top")
        if i<5:
            fig.add_artist(Line2D([.053,.945],[y-.086]*2,color=light,lw=1.3))
    note(fig,"进一步验证应优先检查 highD 风险漏检、低概率危险候选的赋权和跨录像阈值迁移。三项都直接影响避撞决策的输入。")
    save(fig,"09_protocol")


def merge():
    doc=fitz.open()
    names=["模型架构","预测精度","轨迹案例","位置覆盖与模态外概率","模块消融","概率再校准","风险识别","风险不确定性与相态","实验设置"]
    for i in range(1,10):
        path=next(D.glob(f"{i:02d}_*.pdf"))
        with fitz.open(path) as src:
            doc.new_page(width=1152,height=691.2).show_pdf_page(fitz.Rect(0,0,1152,691.2),src,0)
    doc.set_toc([[1,n,i+1] for i,n in enumerate(names)])
    doc.set_metadata({"title":"QTP 运动条件细化与风险识别实验","author":"QTP"})
    doc.save(R/"QTP_实验与架构.pdf",garbage=4,deflate=True)
    doc.close()


if __name__=="__main__":
    estimates()
    performance()
    cases()
    uncertainty()
    ablation()
    recalibration()
    rows,summary=evaluate_risk()
    risk_cci(rows,summary)
    methods()
    merge()
