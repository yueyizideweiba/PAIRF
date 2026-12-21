from method import *
def evidence():
    f,ax=plt.subplots(1,3,figsize=(width,2.1))
    f.subplots_adjust(left=.066,right=.987,bottom=.236,top=.844,wspace=.405)
    s=pd.read_csv(home/'study/readout.csv').query('start==12 and ds!="All"')
    a=ax[0]
    for j,(name,lab,col,m) in enumerate([('GRU','GRU',grey,'s'),('Transformer','Transformer',gold,'^'),('full_37','QTP',blue,'o')]):
        v=s[s.model==name]; x=np.arange(4)+.21*(j-1)
        a.vlines(x,v.ade,v.map_ade,lw=1.1,color=col)
        a.scatter(x,v.map_ade,marker=m,s=15,facecolors='white',edgecolors=col,lw=.8,zorder=3)
        a.scatter(x,v.ade,marker=m,s=12,color=col,lw=.6,label=lab,zorder=4)
    a.set(xticks=np.arange(4),xticklabels=['inD','rounD','highD','exiD'],ylim=(0,.9),ylabel='单轨迹 ADE / m')
    a.legend(loc='upper right',handletextpad=.22,handlelength=1,borderaxespad=.13,fontsize=7.4)
    a.set_xlim(-.48,3.46)
    a.tick_params(axis='x',labelsize=7.3,pad=3)
    a.set_yticks([0,.2,.4,.6,.8])
    panel(a,'(a)   最高权重与加权选轨')
    a=ax[1]
    d=pd.read_csv(root/'coverage.csv')
    a.axhline(95,ls=':',color=grey,lw=.85)
    for j,(key,col,l,m) in enumerate([('same_mode',red,'逐时半径','s'),('simultaneous',teal,'整轨半径','o')]):
        a.bar(np.arange(4)+(j-.5)*.34,100*d[key],width=.32,fc=shade(col,.30),ec=col,lw=.6,label=l,hatch='///' if not j else None)
    a.set(xticks=np.arange(4),xticklabels=d.domain,ylim=(0,103),ylabel='整轨覆盖率 / %')
    a.tick_params(axis='x',labelsize=7.0,pad=3)
    a.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,-.44),columnspacing=1.1,fontsize=7.2,handlelength=1.1,handletextpad=.4)
    panel(a,'(b)   同候选全程覆盖')
    a=ax[2]
    b=pd.read_csv(root/'bins.csv').query('domain=="All"')
    a.plot([0,1],[0,1],color=grey,lw=.8,ls='--')
    for k,col,l,m in [('uncalibrated',gold,'校准前','^'),('full_37',blue,'校准后','o')]:
        d=b[b.model==k]
        a.scatter(d.p,d.freq,marker=m,fc='none',ec=col,s=19,lw=.9,label=l)
        d=d[d.n>=30];a.scatter(d.p,d.freq,marker=m,color=col,s=17)
    a.set(xlim=(-.03,1),ylim=(-.04,1),xticks=[0,.5,1],yticks=[0,.5,1],xlabel='预测失配概率',ylabel='实测失配比例')
    a.legend(loc='upper left',fontsize=7.3,handlelength=1,borderaxespad=.15,handletextpad=.38)
    panel(a,'(c)   终点失配校准')
    for a in ax:a.grid(axis='y');a.tick_params(axis='y',pad=1);a.yaxis.labelpad=1.5
    save(f,'06_evidence')
def action():
    f,ax=plt.subplots(1,3,figsize=(width,2.24))
    f.subplots_adjust(left=.071,right=.983,bottom=.305,top=.84,wspace=.41)
    c=data('switch');db=pd.read_csv(home/'cases.csv')
    tab=db.query('other==76 and delay==0.7')
    a=ax[0]
    t=np.array([z['frame']-c.f for z in c.series])/25
    for k,col,l,ls in [('unguarded',red,'仅场景','-'),('selected',blue,'双约束','--')]:
        a.step(t,[2*z[k] for z in c.series],ls=ls,color=col,label=l,where='post')
    a.axvline(0,color=grey,lw=.85,ls=':')
    a.set(xlim=(-3,2.1),xticks=[-3,-2,-1,0,1,2],ylim=(-.24,6.5),yticks=[0,2,4,6],ylabel='制动幅值 / (m/s²)',xlabel='相对决策时刻 / s')
    panel(a,'(a)   逐帧独立求解')
    for i,a in enumerate(ax[1:]):
        for key,col,l,ls in [(0,blue,'保持','--'),(6,red,'制动 6 m/s²','-')]:
            d=tab[tab.brake==key]
            if i==0:
                a.plot(d.time,d.cumulative,c=col,ls=ls,label=l,marker='o',markevery=2,ms=3.0)
                a.set(ylim=(-.02,.54),yticks=[0,.2,.4],ylabel='累计接触分值')
            else:
                p=c.tr[76];g=np.array([[(*p[f].position,p[f].yaw) for f in range(c.f+1,c.f+76)]])
                gaps=np.array([sat_margin([c.obj],[c.cur[76]],g[:,j-1:j],np.array([j/25]))[0,0,key//2] for j in range(1,76)])
                a.plot(np.arange(1,76)/25,gaps,c=col,ls=ls,label=l)
                a.set(ylim=(-2,11),yticks=[0,5,10],ylabel='分离轴裕度 / m')
        a.set(xticks=[0,1,2,3],xlim=(0,3.05),xlabel='预测时距 / s' if i==0 else '回放时距 / s')
        panel(a,['(b)   76 号车的预测分值','(c)   76 号车的几何检验'][i])
    ax[2].axhspan(-2,0,color='#FCE1DB')
    ax[2].plot([2.60],[0],'o',c=red,ms=4)
    ax[2].annotate('2.60 s',xy=(2.60,0),xytext=(.47,1.5),fontsize=7.8,arrowprops=dict(arrowstyle='->',lw=.78))
    for a in ax:
        a.grid(axis='y');a.tick_params(pad=1.8);a.yaxis.labelpad=1.8;a.xaxis.labelpad=2.
    for a,u in zip(ax[:2],[.49,1.25]):
        a.legend(loc='lower center',bbox_to_anchor=(u,-.62),ncol=2,handlelength=1.55,handletextpad=.46,columnspacing=1.2)
    save(f,'08_trace')
def sensitivity():
    f,ax=plt.subplots(1,3,figsize=(width,2.24))
    f.subplots_adjust(left=.075,right=.986,bottom=.273,top=.84,wspace=.47)
    a=ax[0]
    z=pd.read_csv(home/'study/dense.csv.gz')
    z=z[z.method.str.startswith('tau')].groupby('method')[['either','new_actor']].sum()
    z.index=z.index.str[3:].astype(float);z=z.sort_index()
    a.plot(z.index,z.either,color=blue,marker='o',ms=3.4)
    a.axvline(.02,ls=':',color=ink,lw=.8)
    a.annotate('0.02',xy=(.02,401),xytext=(.032,520),arrowprops=dict(arrowstyle='->',lw=.74))
    a.set_xscale('symlog',linthresh=.01)
    a.set_xticks([0,.01,.1,1],['0','0.01','0.1','1'])
    a.set(xlabel='个体增量上限',ylabel='接触时刻数',ylim=(350,614),yticks=[400,500,600])
    panel(a,'(a)   个体预算扫描')
    a=ax[1]
    d=pd.read_csv(home/'study/score_replay.csv')
    a.plot([0,1],[0,1],ls=':',c=grey)
    t=pd.read_csv(home/'study/score_replay_old.csv')
    a.plot(t.mean_score,t.observed,'s--',color=red,ms=3.4,label='分块近似')
    a.plot(d.mean_score,d.observed,'o-',color=teal,ms=3.8,label='PAIRF')
    a.legend(loc='upper left',fontsize=7.3,handlelength=1,borderaxespad=.08,handletextpad=.33)
    a.set(xlim=(-.04,1.03),ylim=(-.05,1.03),xticks=[0,.5,1],yticks=[0,.5,1],xlabel='保持分值',ylabel='回放接触比例')
    panel(a,'(b)   分值与接触比例')
    a=ax[2]
    df=pd.read_csv(home/'study/road.csv.gz')
    m=df.groupby('rule')[['contact_l','contact_c','new_l','new_c']].sum().loc[['keep','line_scene','line_net','arc_scene','arc_net']]
    a.set_position([.782,.22,.209,.61])
    a.imshow(m.values[:,:2],cmap=LinearSegmentedColormap.from_list('q',['#D4EEE8','#61B0C4','#1A5085']),vmin=95,vmax=460,aspect='auto')
    for i,row in enumerate(m.values):
        for j in range(2):
            a.text(j,i,str(row[j])+' / '+str(row[j+2]),size=7.9,ha='center',va='center',c='white' if row[j]>315 else ink)
    a.set_xticks([0,1],['直线','圆弧'])
    a.set_yticks(range(5),['保持','直·场景','直·双限','弧·场景','弧·双限'])
    a.hlines([.5,2.5],-.5,1.5,color='white',lw=.9)
    a.set_xlabel('回放路径',labelpad=2)
    a.tick_params(pad=2,length=0)
    for sp in a.spines.values():sp.set_visible(False)
    f.text(.705,.88,'(c)   环岛接触数 / 对象新增数',size=8.5,weight='bold')
    for a in ax[:2]:
        a.grid(axis='y');a.tick_params(pad=1.8);a.yaxis.labelpad=1.8;a.xaxis.labelpad=2.3
    save(f,'legacy_09_sensitivity')
if __name__=='__main__':
    from illustrations import evidence,switch,residual
    evidence();switch(True);residual(True)
