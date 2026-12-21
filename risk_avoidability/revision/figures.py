"""Publication figures. Final width 168 mm. Sources in results/; no panel-wise normalization.
01–02: method and same-mode path constraint; schematic with no implied empirical scales.
03–04: per-horizon mean errors (m, lower) & empirical coverage (%, nominal 95); all 6219.
05: macro AUC and transferred rates (higher TPR, lower FPR), 46-recording percentile CI.
06: 4 examples per selection protocol; absolute score and signed change, ego frame in metres.
07: a single intervened window, transfer and observed trajectory replay kept separate.
08: identical complete subset, SAT counts and transfer limits. 09: independent twin study.
"""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch,Ellipse
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
root=Path('revision/results')
out=Path('revision/figures')
teal='#1F6F5F';ink='#171D20';muted='#5E686D';light='#CDD7D8';pale='#E3EFEC';risk='#B9562D';navy='#173B4B'
mpl.rcParams.update({'font.family':['DejaVu Sans','WenQuanYi Micro Hei'],'font.size':8.7,'axes.titlesize':9.4,
                     'axes.titlepad':8,'axes.labelpad':4,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.spines.left':False,'axes.linewidth':.6,'axes.edgecolor':light,'text.color':ink,
                     'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted,'xtick.major.size':2.7,
                     'ytick.major.size':0,'axes.axisbelow':True,'pdf.fonttype':42,'svg.fonttype':'path',
                     'grid.linewidth':.55,'grid.color':'#DFE5E4','legend.frameon':False,'lines.linewidth':1.55})
W=168/25.4
ds=['inD','rounD','highD','exiD']
def save(fig,n):
    for ext in ['pdf','svg','png']:fig.savefig(out/(n+'.'+ext),dpi=360,facecolor='white')
    plt.close(fig)
def grid(a,title):
    a.grid(axis='y')
    a.set_title(title,loc='left',weight='bold')
def joint(fig,axes,n=3):
    h,l=axes.get_legend_handles_labels()
    fig.legend(h,l,loc='lower center',ncol=n,bbox_to_anchor=(.5,-.005),columnspacing=1.4)
def sketch(h):
    f=plt.figure(figsize=(W,h))
    a=f.add_axes([0,0,1,1]);a.axis('off');a.set(xlim=(0,100),ylim=(0,h*100/W))
    return f,a
def arrow(a,p,q,c=muted):
    a.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=9,linewidth=.9,color=c))
def label(a,x,y,t,**kw):
    a.text(x,y,t,va='center',ha='center',**kw)
def vehicle(a,x,y,c,ang=0):
    def poly(vertices,col):
        u=np.deg2rad(ang)
        a.add_patch(Polygon(np.array(vertices)@np.array([[np.cos(u),np.sin(u)],[-np.sin(u),np.cos(u)]])+[x,y],fc=col,ec='none'))
    poly([(-2,-1),(1.5,-1),(2,-.7),(2,.7),(1.5,1),(-2,1)],c)
    poly([(.3,-.76),(1,-.64),(1,.64),(.3,.76)],'white')
    poly([(-1.5,-.68),(-1.1,-.72),(-1.1,.72),(-1.5,.68)],'white')
def framework():
    f,a=sketch(2.3)
    for i,t in enumerate(['轨迹观测','分位数预测','动作条件积分','约束决策']):
        x=12.5+25*i
        label(a,x,32,f'{i+1:02}   '+t,color=teal,weight='bold',fontsize=10)
        a.plot([x-10,x+10],[29,29],lw=.8,c=light)
        if i<3:arrow(a,(x+10.3,19),(x+14.6,19))
    for y in (12,20,28):
        a.plot([2,22],[y,y],ls='--' if y==20 else '-',color=light,lw=1)
    for x,y,c in [(9,16,teal),(18,16,muted),(12,24,muted)]:
        vehicle(a,x,y,c)
        a.plot([x-6,x-2.7],[y,y],c=c,lw=1,ls=':')
    u=np.linspace(0,1,51)
    for j in range(8):
        y=18+((j-3)*1.85)*u**2
        a.plot(29+17*u,y,c=teal if j==5 else '#95A9AD',lw=1.6 if j==5 else .8)
        a.scatter(46,y[-1],color=teal if j==5 else muted,s=9)
    a.fill_between(29+17*u,18+2.2*u**2,18+5.2*u**2,color=teal,alpha=.15)
    vehicle(a,29,18,ink)
    for j in (0,1,2):
        a.add_patch(Ellipse((64,20),13-3*j,6-1.4*j,angle=-31,fc=teal,alpha=.10+j*.08))
    a.add_patch(Rectangle((57,14),9,7,fc='none',ec=muted,lw=.8,ls='--'))
    vehicle(a,61.5,17.5,ink)
    vehicle(a,64,20,teal,-31)
    arrow(a,(53.5,17.5),(59,17.5))
    for j in range(4):
        x=81+4.4*j
        label(a,x,24,str(j*2),color=muted)
        for i in range(2):
            ok=(j in [1,2]) if not i else (j in [0,1])
            a.add_patch(Rectangle((x-1.9,19-4.4*i),3.8,3.8,fc=pale if ok else '#F0F2F2',ec='none'))
            label(a,x,20.9-4.4*i,'+' if ok else '−',color=teal if ok else muted,weight='bold')
    label(a,87.5,12.4,'两项均满足的最轻制动',fontsize=8.3)
    a.add_patch(Rectangle((83.4,14.3),4,8.8,fc='none',ec=teal,lw=1.1))
    for i,(t,s) in enumerate([('最多 20 帧历史','目标运动与邻车相对状态'),('8 条候选与失配分支','概率校准与位置区域分离'),
                              ('4 种制动 × 2 种延迟','固定他车预测，逐车积分'),('总分值与个体增量','无解时返回受限最小值')]):
        label(a,12.5+25*i,7.5,t,weight='bold')
        label(a,12.5+25*i,3.1,s,color=muted,fontsize=8.4)
    save(f,'01_framework')
    f,a=sketch(2.22)
    for x,t in [(1,'a   速度坐标系下的残差'),(35,'b   逐时集合允许切换候选'),(69,'c   整轨区域要求同一候选')]:
        a.text(x,30,t,weight='bold',fontsize=9.3)
    x=4+25*u
    a.plot(x,13+0*u,'--',c=muted,lw=1)
    for j in range(8):
        y=13+(j-2)*2.2*u**2
        a.plot(x,y,c=teal if j==4 else '#ADBFBE',lw=1.6 if j==4 else .8)
    arrow(a,(28.8,13),(28.8,17.5),teal)
    vehicle(a,4,13,ink)
    label(a,20,9,'恒速外推',color=muted)
    label(a,17,3,'二至四次项保持初速连续')
    for x0,s in [(36,3.05),(70,7.7)]:
        x=x0+27*u
        for sign,c in [(1,teal),(-1,muted)]:
            y=16+sign*(3+1.4*u)
            a.fill_between(x,y-s,y+s,color=c,alpha=.12)
            a.plot(x,y,c=c,lw=1.1,ls='--' if sign<0 else '-')
        path=16+3*np.cos(np.pi*u)
        a.plot(x,path,c=ink,lw=1,marker='o',markevery=10,ms=3.4)
        label(a,x0+13.5,3,r'$\min_k\,d_{kt}\leq q_t$' if x0==36 else r'$\min_k\max_t\,d_{kt}\leq q_{\mathrm{path}}$',fontsize=10)
    save(f,'02_path')
def forecasts():
    d=np.load(root/'test.npz');dom=d['ids'][:,0];i=np.arange(len(dom))
    paths=d['qt'][...,1]; top=paths[i,d['p'].argmax(1)]
    f,ax=plt.subplots(2,2,figsize=(W,3.85))
    f.subplots_adjust(left=.09,right=.98,top=.90,bottom=.23,hspace=.62,wspace=.24)
    for j,a in enumerate(ax.flat):
        for p,name,c,ls in [(d['gru'],'GRU',muted,'--'),(top,'新版 QTP',teal,'-')]:
            v=np.linalg.norm(p-d['gt'],axis=-1)[dom==j].mean(0)
            a.plot(np.arange(1,16)*.2,v,ls,c=c,label=name,lw=1.6 if c==teal else 1.15)
        grid(a,'abcd'[j]+'   '+ds[j])
        a.set(xlim=(0,3),ylim=(0,2.55 if j<2 else .7),xticks=[0,1,2,3])
        if j%2==0:a.set_ylabel('误差 / m')
        if j>1:a.set_xlabel('预测时距 / s')
    joint(f,ax[0,0]);save(f,'03_forecast')
    f,ax=plt.subplots(1,2,figsize=(W,2.68))
    f.subplots_adjust(left=.09,right=.98,top=.86,bottom=.28,wspace=.37)
    c=pd.read_csv(root/'coverage.csv')
    a,b=ax
    a.axhline(95,ls=':',c=muted,lw=1)
    for j,(k,name,col,m) in enumerate([('same_mode','逐时半径下整轨覆盖',muted,'x'),('marginal','逐时覆盖',ink,'o'),('simultaneous','整轨校准后',teal,'s')]):
        a.plot(np.arange(4)+(j-1)*.14,100*c[k],ls='',marker=m,c=col,label=name,ms=5)
    a.set(xticks=range(4),xticklabels=ds,ylim=(45,103),ylabel='经验覆盖率 / %')
    grid(a,'a   位置覆盖')
    b.plot([0,1],[0,1],'--',color=light,lw=1)
    v=pd.read_csv(root/'bins.csv').query('domain=="All" and model=="full_37"')
    for ok,mark,col,name in [(v.n>=30,'o',teal,'n ≥ 30'),(v.n<30,'x',muted,'n < 30')]:
        b.scatter(v.p[ok],v.freq[ok],marker=mark,color=col,s=24,label=name)
    b.set(xlim=(-.04,1.01),ylim=(-.04,1.01),xlabel='预测失配概率',ylabel='实际失配比例',xticks=[0,.5,1])
    grid(b,'b   终点失配可靠性')
    b.legend(loc='upper left',fontsize=8.2)
    joint(f,a);save(f,'04_calibration')
def warning():
    f,(a,b)=plt.subplots(1,2,figsize=(W,2.83))
    f.subplots_adjust(left=.16,right=.98,top=.86,bottom=.21,wspace=.43)
    df=pd.read_csv(root/'warning.csv').groupby('method').mean(numeric_only=True)
    ci=pd.read_csv(root/'warning_ci.csv').set_index('method')
    methods=['s_thw','s_rss','s_ncf_decay','s_ttc','prior','s_ttc_qtp','ours']
    names=['THW','RSS','NC Field','TTC','旧版','TTC+QTP','新版']
    for i,k in enumerate(methods):
        c=teal if k=='ours' else muted
        a.plot([ci.lo[k],ci.hi[k]],[i,i],c=c,lw=1.2)
        a.plot(df.AUC[k],i,'o',c=c,ms=5 if k=='ours' else 4)
    a.set(yticks=np.arange(7),yticklabels=names,xlim=(.36,.91),xlabel='宏平均 AUC')
    a.grid(axis='x')
    a.set_title('a   录像级 95% 区间',loc='left',weight='bold')
    d=pd.read_csv(root/'transfer.csv').groupby(['method','budget']).mean(numeric_only=True)
    for k,name,m,c in [('s_ttc','TTC','x',muted),('s_ttc_qtp','TTC+QTP','^',ink),('ours','新版','o',teal)]:
        r=d.loc[k]
        b.plot(100*r.FPR,100*r.TPR,marker=m,c=c,ms=4.4,label=name,lw=1.3,ls='-' if k=='ours' else '--')
    b.set(xlabel='实际误报率 / %',ylabel='检出率 / %',xlim=(0,23),ylim=(0,63))
    grid(b,'b   留一录像阈值迁移');b.legend(loc='lower right',fontsize=8.2)
    save(f,'05_warning')
def maps():
    f,ax=plt.subplots(4,3,figsize=(W,6.25))
    f.subplots_adjust(left=.115,right=.985,bottom=.15,top=.93,wspace=.11,hspace=.25)
    cm=LinearSegmentedColormap.from_list('absolute',['#FBFCFC','#E0EFEB','#B7D7D1','#8EBBB9','#699A9F'])
    diff=LinearSegmentedColormap.from_list('difference',[navy,'#70AEAE','#FFFFFF','#EBC59C',risk])
    for j,name in enumerate(ds):
        q=np.load(root/('map_'+name+'.npz'))
        x,y=q['xx'],q['yy']
        p,s=q['scores']
        for i,z in enumerate([p,s,s-p]):
            a=ax[j,i]
            n=Normalize(-1 if i==2 else 0,1)
            a.pcolormesh(x,y,z,cmap=diff if i==2 else cm,norm=n,shading='gouraud',rasterized=True)
            if i<2:a.contour(x,y,z,[.05],colors=[navy],linewidths=.65)
            else:
                for v,c,ls in [(-.05,teal,"--"),(.05,risk,"-")]:
                    if z.min()<v<z.max():a.contour(x,y,z,[v],colors=[c],linewidths=.7,linestyles=[ls])
            if i<2:
                a.contour(x,y,z,[.5,.95],colors=[teal,navy],linewidths=[.42,.45],linestyles=['--',':'])
                a.text(.96,.91,f'{z[39,60]:.3f}',transform=a.transAxes,ha='right',va='top',
                       fontsize=8.4,bbox=dict(ec='none',fc='white',alpha=.9,pad=1.6))
            a.plot(0,0,marker='+',mec='white',ms=9,mew=2.9)
            a.plot(0,0,marker='+',mec=ink,ms=8,mew=1.35)
            h=x.max();a.set(xlim=(-h,h),ylim=(-h*.65,h*.65),aspect='equal',xticks=[-10,0,10],yticks=[-5,0,5])
            a.tick_params(length=0,pad=2,labelleft=i==0,labelbottom=j in (1,3))
            if not i:a.set_ylabel(name+'\n'+str(q['a']*2)+' m/s²',rotation=0,labelpad=22,va='center')
            if j==0:a.set_title(['a   保持','b   制动','c   制动减保持'][i],weight='bold')
    for x,w,ct,n in [(.15,.48,cm,Normalize(0,1)),(.727,.24,diff,Normalize(-1,1))]:
        cb=f.colorbar(mpl.cm.ScalarMappable(norm=n,cmap=ct),cax=f.add_axes([x,.064,w,.016]),orientation='horizontal',ticks=[n.vmin,(n.vmin+1)/2,1])
        cb.outline.set_visible(False)
    save(f,'06_fields')
def transfer():
    cases=json.loads((root/'replay/rounD_21.json').read_text())['cases']
    z=next(c for c in cases if c['ego']==556)['rows']
    r=next(v for v in z if v['frame']==21249)
    f,(a,b)=plt.subplots(1,2,figsize=(W,2.63))
    f.subplots_adjust(left=.085,right=.98,bottom=.31,top=.85,wspace=.32)
    t=np.array([v['frame']-21249 for v in z])/25
    for k,l,c,ls in [('unguarded','仅限制总分值',muted,'--'),('selected','增加个体约束',teal,'-')]:
        a.step(t,[v[k]*2 for v in z],where='post',color=c,ls=ls,label=l,lw=1.4)
    a.axvline(0,c=ink,ls=':',lw=1)
    a.set(xlim=(-3,3),ylim=(-.3,6.5),xticks=[-3,0,3],yticks=[0,2,4,6],ylabel='制动 / (m/s²)',xlabel='相对时间 / s')
    grid(a,'a   逐帧独立决策')
    p=np.array(r['pair'])
    for k,c,m in [(555,muted,'s'),(557,teal,'o')]:
        v=p[:,:,r['ids'].index(k)]
        b.plot(np.arange(4)*2,v.max(0),marker=m,c=c,label='目标 '+str(k),ls='--' if k==555 else '-')
    b.set(xlabel='制动 / (m/s²)',ylabel='两种延迟中较高的分值',xticks=[0,2,4,6],ylim=(0,.6))
    grid(b,'b   第 21 249 帧的个体风险')
    f.legend(loc='lower center',ncol=4,columnspacing=1.2);save(f,'07_transfer')
def sensitivity():
    df=pd.read_csv(root/'dense.csv.gz')
    z=df[df.method.str.startswith('tau')].groupby('method')[['either','new_actor']].sum()
    z.index=z.index.str[3:].astype(float);z=z.sort_index()
    f,ax=plt.subplots(1,2,figsize=(W,2.38));f.subplots_adjust(left=.093,right=.98,top=.84,bottom=.25,wspace=.31)
    for i,k in enumerate(['either','new_actor']):
        a=ax[i];a.plot(z.index,z[k],'-o',color=teal,ms=4)
        a.axvline(.02,c=muted,lw=.9,ls='--')
        a.set(xscale='symlog',xlim=(-.001,1.1),xlabel='个体增量上限',ylabel='时刻数' if i==0 else '')
        a.set_xscale('symlog',linthresh=.01)
        a.set_xticks([0,.01,.05,.2,1],['0','0.01','0.05','0.2','1'])
        grid(a,['a   任一延迟下接触','b   新增接触对象'][i])
    save(f,'08_sensitivity')
def twin():
    d=np.load(root/'twin.npz');t=d['t']
    f,ax=plt.subplots(1,2,figsize=(W,2.8));f.subplots_adjust(left=.105,right=.98,top=.85,bottom=.31,wspace=.24)
    for i,a in enumerate(ax):
        a.axvspan(0,.5,color=pale)
        a.axhspan(-3.2,3.2,color='#F1E5DA')
        a.plot(t,d['y'][i],color=risk,ls=':',label='横向来车')
        a.plot(t,d['x'][0],color=teal,label='自车先让行')
        a.plot(t,d['x'][1],color=ink,ls='--',label='自车先通过')
        a.set(xlabel='时间 / s',ylabel='沿各自道路的位置 / m' if not i else '',ylim=(-33,24),xlim=(0,3.5))
        grid(a,['a   来车先行','b   来车延缓'][i])
    joint(f,ax[0]);save(f,'09_twins')

def bundles():
    d=np.load(root/'test.npz')
    gt=d['gt'];cv=d['cv'];paths=d['qt'][...,1]
    ids=d['ids'];rows=[]
    f,ax=plt.subplots(2,2,figsize=(W,4.35));f.subplots_adjust(left=.105,right=.982,top=.915,bottom=.207,wspace=.29,hspace=.5)
    for j,a in enumerate(ax.flat):
        idx=np.where((ids[:,0]==j)&(np.linalg.norm(cv[:,-1],axis=1)>6))[0]
        err=np.linalg.norm(gt-cv,axis=-1).mean(1)
        k=idx[np.argsort(err[idx])[int(.9*len(idx))]]
        rows.append(ids[k])
        u=cv[k,-1]/np.linalg.norm(cv[k,-1]); rot=np.array([[u[0],-u[1]],[u[1],u[0]]])
        def xy(z):return (z@rot).T
        for m,r in enumerate(paths[k]):
            a.plot(*xy(r),color='#AABDBB',lw=.9,label='候选' if not m else None)
        a.plot(*xy(cv[k]),ls=':',color=muted,lw=1.2,label='恒速')
        a.plot(*xy(paths[k,d['p'][k].argmax()]),color=teal,label='首选')
        a.plot(*xy(gt[k]),ls='--',marker='o',markerfacecolor='white',markevery=3,color=ink,lw=1.1,ms=3.1,label='实测')
        grid(a,'abcd'[j]+'   '+ds[j]+'   '+str(ids[k,2])+' / '+str(ids[k,3])+' / '+str(ids[k,4]))
        if j%2==0:a.set_ylabel('法向位移 / m')
        if j>1:a.set_xlabel('沿初速方向位移 / m')
    joint(f,ax[0,0],4);save(f,'10_bundles')
    np.savetxt(root/'bundle_ids.csv',np.array(rows),fmt='%d',delimiter=',',header='domain,split_recording,file,ego,frame,fps',comments='')


def deadlines():
    z=pd.read_csv(root/'continuous.csv')
    b=pd.read_csv(root/'information.csv')
    f,ax=plt.subplots(1,2,figsize=(W,2.66))
    f.subplots_adjust(left=.089,right=.977,top=.84,bottom=.27,wspace=.31)
    a=ax[0]
    for j,n in enumerate([7,14,35]):
        x=z[z.n==n]['last'].values
        t=np.r_[np.unique(x),.8]
        a.step(t,[(x>=v).sum() for v in t],where='pre',ls=[':', '--','-'][j],
               lw=1.7,color=[risk,ink,teal][j],label=f'{3.5/n:g} s')
    a.set(xlim=(0,.8),ylim=(-1,103),xlabel='要求共同执行的时长 / s',ylabel='仍有共同前缀的场景对数')
    a.legend(loc='upper right',handlelength=1.7,borderaxespad=.03)
    grid(a,'a   控制间隔的影响')
    a=ax[1]; sub=b[(b.sigma==.25)&(b.delay==.1)]
    for j,k in enumerate(['mean','example']):
        a.plot(sub.t,100*sub[k],['o-','s--'][j],color=[teal,ink][j],ms=3.5,label=['98 对均值','图 1 示例'][j])
    a.set(xlim=(-.02,.82),ylim=(0,54),xlabel='单次观测发生时刻 / s',ylabel='最小失败率 / %')
    a.legend(loc='lower left',borderaxespad=.1)
    grid(a,'b   观测越晚，信息未必越有用')
    for a in ax:a.set_xticks(np.arange(5)*.2)
    save(f,'11_information')


def robustness():
    x=pd.read_csv(root/'curvature.csv')
    y=pd.read_csv(root/'dense.csv.gz').query('method=="keep"')
    d=y.merge(pd.read_csv(root/'windows.csv'),on=['ds','r','e','f'],validate='one_to_one')
    t=d.groupby(pd.cut(d.keep,[-1,.01,.05,.2,.5,.95,1]),observed=True).agg(
        n=('keep','size'),mean_score=('keep','mean'),observed=('either','mean'))
    t.to_csv(root/'score_replay.csv')
    f,ax=plt.subplots(1,2,figsize=(W,2.85))
    f.subplots_adjust(left=.106,right=.968,top=.84,bottom=.26,wspace=.36)
    a=ax[0]
    a.plot([0,1],[0,1],ls=':',c=muted,lw=1)
    a.plot(t.mean_score,t.observed,'o-',color=teal,ms=4)
    a.set(xlim=(-.025,1.03),ylim=(-.025,1.03),xlabel='箱内平均保持分值',ylabel='箱内实测轨迹回放接触比例')
    grid(a,'a   分值与回放接触比例')
    a=ax[1]
    for j,key in enumerate(['keep','unguarded','selected']):
        z=x[x.method==key]
        a.scatter(100*z.either_line/z.n,100*z.either/z.n,marker=['o','s','^'][j],
                  color=[muted,risk,teal][j],s=[22,21,23][j],facecolors='none' if j==0 else None,
                  lw=.9,label=['保持','仅场景预算','增加个体约束'][j])
    a.plot([0,45],[0,45],ls=':',c=muted,lw=1)
    a.set(xlim=(-2,46),ylim=(-2,46),xlabel='直线回放接触率 / %',ylabel='圆弧回放接触率 / %')
    grid(a,'b   环岛逐录像路径敏感性')
    a.legend(loc='lower right',fontsize=7.8,handletextpad=.1,borderaxespad=.05)
    save(f,'12_robustness')

if __name__=='__main__':
    out.mkdir(exist_ok=True)
    framework();forecasts();warning();maps();transfer();sensitivity();bundles()
    robustness();twin();deadlines()
