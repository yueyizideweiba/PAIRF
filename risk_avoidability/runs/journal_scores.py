from journal_style import *
from tools import score_holdout as sh
from sklearn.metrics import roc_curve,roc_auc_score,confusion_matrix
from scipy.special import ndtri

def bars(ax,z,names,cs,decimal=2,rot=0):
    rect=ax.bar(np.arange(len(z)),z,color=cs,width=.64,edgecolor='#263343',linewidth=.45)
    ax.set_xticks(np.arange(len(z)),names,rotation=rot,ha='right' if rot else 'center')
    ax.bar_label(rect,fmt='%.'+str(decimal)+'f',fontsize=8,padding=3)
    ax.set_ylim(0,max(z)*1.22)
    ax.yaxis.set_major_locator(MaxNLocator(5))
def forecast():
    a=dict(np.load(ROOT/'forecasts.npz'));h=dict(np.load('runs/qtp_study/trajectories.npz'))
    assert np.array_equal(a['ids'],h['ids'])
    d=a['ids'][:,0];y=a['gt'];q=a['QTP'];idx=np.arange(len(d))
    models=['CV','CA','GRU','Transformer','QTP'];rows=[];best={};errors={}
    for k in models:
        single=k in models[:2]
        paths=q[...,1] if k=='QTP' else a[k][:,None] if single else a[k]
        prob=a['weights'][:,:8] if k=='QTP' else np.ones((len(y),1)) if single else a[k+'_p']
        best[k]=paths[idx,prob.argmax(1)]
        dist=np.linalg.norm(paths-y[:,None],axis=-1)
        errors[k]=dist[idx,prob.argmax(1)]
        for ds in ['All']+dslist:
            m=idx if ds=='All' else idx[d==domains.index(ds)]
            row=dict(dataset=ds,model=k,n=len(m),ADE=errors[k][m].mean(),FDE=errors[k][m,-1].mean())
            if not single:
                row.update(minADE8=dist[m].mean(2).min(1).mean(),minFDE8=dist[m,:,-1].min(1).mean(),MR2=(dist[m,:,-1].min(1)>2).mean())
            rows.append(row)
    table(rows,'prediction')
    df=pd.DataFrame(rows);allrows=df[df.dataset=='All']
    print(allrows.to_string(index=False))
    fig,ax=plt.subplots(1,3,figsize=(11,3.25));fig.subplots_adjust(wspace=.37)
    for j,(k,label) in enumerate([('ADE','(a) 首选轨迹 ADE / m'),('minADE8','(b) minADE@8 / m'),('minFDE8','(c) minFDE@8 / m')]):
        start=2 if j else 0
        bars(ax[j],allrows[k].values[start:],models[start:],colors[start:5],3,26)
        grid(ax[j],title=label)
    save(fig,'fig_prediction_compare_zh')
    fig,ax=plt.subplots(1,4,figsize=(11.6,2.7));fig.subplots_adjust(wspace=.34)
    for j,ds in enumerate(dslist):
        for k,c,ls in zip(models,colors,['--',':','-.','-','-']):
            ax[j].plot(T,errors[k][d==domains.index(ds)].mean(0),c=c,ls=ls,marker='o' if k=='QTP' else None,ms=3,markevery=3)
        grid(ax[j],'预测时距 / s','位置误差 / m' if not j else None,'('+chr(97+j)+') '+ds)
        ax[j].set_ylim(bottom=0)
    key(fig,models,[line(c,l) for c,l in zip(colors,['--',':','-.','-','-'])])
    save(fig,'分时距预测误差')
    fig,ax=plt.subplots(2,2,figsize=(10,6.2));fig.subplots_adjust(hspace=.55,wspace=.26)
    samples=[]
    for j,ds in enumerate(dslist):
        m=np.where((d==domains.index(ds))&(np.linalg.norm(y[:,-1],axis=1)>6))[0]
        order=m[np.argsort(errors['CV'][m].mean(-1))]
        i=order[int(.9*len(m))]
        samples.append(a['ids'][i].tolist())
        u=y[i,-1]/np.linalg.norm(y[i,-1]);rot=np.array([[u[0],-u[1]],[u[1],u[0]]])
        b=ax.flat[j]
        b.plot(*(q[i,...,1]@rot).transpose(2,1,0),lw=.8,color='#d8a795',alpha=.8)
        for k,c,l in zip(models,colors,['--',':','-.','-','-']):
            b.plot(*(best[k][i]@rot).T,color=c,ls=l,lw=1.5,marker='o' if k=='QTP' else None,ms=2.7,markevery=2)
        b.plot(*(y[i]@rot).T,color='black',lw=1.15,marker='x',ms=4,markevery=2)
        b.scatter(0,0,s=15,c='black')
        grid(b,'沿终点方向位移 / m','法向位移 / m',f"({chr(97+j)}) {ds}   车辆 {a['ids'][i,3]}   帧 {a['ids'][i,4]}",'both')
    key(fig,models+['实测','QTP 候选'],[line(c,l) for c,l in zip(colors,['--',':','-.','-','-'])]+['black','#d8a795'])
    table(pd.DataFrame(samples,columns='domain split recording ego frame fps'.split()),'examples')
    save(fig,'预测轨迹对照')
    yaw=a['yaw'][:,None,None]
    v=((q[...,2]-q[...,0])/(2*ndtri(.95)))**2
    sigma=np.maximum(.001,np.sqrt(np.round(np.cos(yaw)**2*v[...,0]+np.sin(yaw)**2*v[...,1],6)))
    s=(np.linalg.norm(q[...,1]-y[:,None],axis=-1)/sigma).min(1)
    fig,ax=plt.subplots(1,2,figsize=(9,3));fig.subplots_adjust(wspace=.29)
    rec=[];cov=[]
    for j,ds in enumerate(dslist):
        m=d==domains.index(ds)
        qt=np.array(cal['groups'][ds]['q'])
        hit=s[m]<=qt
        cov.append([hit.mean()*100,hit.all(1).mean()*100])
        rec.extend([dict(dataset=ds,t=t,q=r,coverage=b,simultaneous=hit.all(1).mean()) for t,r,b in zip(T,qt,hit.mean(0))])
        ax[0].plot(T,hit.mean(0)*100,marker='os^D'[j],ms=3.6,color=[blue,gold,red,green][j],label=ds)
    table(rec,'coverage')
    ax[0].axhline(95,ls='--',color='black',lw=1)
    ax[0].legend(ncol=2,fontsize=8)
    grid(ax[0],'预测时距 / s','覆盖率 / %','(a) 各时刻覆盖率与 95% 目标')
    for j,l in enumerate(['逐时刻平均','全时域同时覆盖']):
        z=ax[1].bar(np.arange(4)+.36*(j-.5),np.array(cov)[:,j],width=.35,color=[blue,gold][j],label=l)
        ax[1].bar_label(z,fmt='%.1f',fontsize=8)
    ax[1].set_xticks(range(4),dslist);ax[1].set_ylim(0,125);ax[1].set_yticks(range(0,101,20));ax[1].legend(ncol=2,loc='upper center')
    grid(ax[1],y='覆盖率 / %',title='(b) 逐时刻与全时域覆盖')
    save(fig,'覆盖率')
    fig,ax=plt.subplots(1,2,figsize=(9,3.6));fig.subplots_adjust(wspace=.32)
    mat=confusion_matrix(h['label'],h['behavior'].argmax(1),labels=np.arange(5),normalize='true')
    names=['稳定','加速','减速','正偏','负偏']
    ax[0].imshow(mat,cmap='Blues',vmin=0,vmax=1)
    ax[0].set(xticks=range(5),yticks=range(5),xticklabels=names,yticklabels=names,xlabel='预测类别',ylabel='位移代理类别',title='(a) 机动分类占比 / %')
    for (i,j),v in np.ndenumerate(mat):ax[0].text(j,i,'%.1f'%(v*100),ha='center',va='center',fontsize=8.5,color='white' if v>.54 else 'black')
    pu=a['weights'][:,-1];miss=np.linalg.norm(q[:,:,-1,:,1]-y[:,None,-1],axis=-1).min(1)>2
    data=[]
    for k in range(10):
        m=(pu>=k/10)&(pu<(k+1)/10)
        if m.any():data.append([pu[m].mean(),miss[m].mean(),m.sum()])
    x,b,n=np.array(data).T
    table(pd.DataFrame(data,columns=['p','miss','n']),'reliability')
    ax[1].plot([0,1],[0,1],ls='--',color=slate,lw=1)
    for ok,c,marker,lab in [(n>=30,blue,'o','样本量 ≥ 30'),(n<30,red,'x','样本量 < 30')]:
        ax[1].scatter(x[ok],b[ok],s=33,c=c,marker=marker,label=lab)
    ax[1].legend(loc='upper left')
    ax[1].set_xlim(-.035,1);ax[1].set_ylim(-.035,1)
    grid(ax[1],'预测模态外概率','观测失配率','(b) 终点失配校准（阈值 2 m）','both')
    save(fig,'机动识别与模态外校准')
    z=pd.read_csv('runs/qtp_study/ablation_summary.csv')
    fig,ax=plt.subplots(1,2,figsize=(8.8,2.8),sharey=True);fig.subplots_adjust(wspace=.13)
    for j,k in enumerate(['minADE','top1_ADE']):
        for i,t in z.iterrows():
            ax[j].errorbar(t['mean_'+k],4-i,xerr=t['sd_'+k],fmt='o',ms=5,c=red if i==0 else blue,capsize=3)
        ax[j].set_yticks(range(4,-1,-1),['完整模型','去除运动特征','去除排序损失','去除机动分支','去除模态注意力'])
        ax[j].set_ylim(-.5,4.5);grid(ax[j],['(a) minADE@8 / m','(b) 首选轨迹 ADE / m'][j],axis='both')
    save(fig,'QTP模块消融')

def risk():
    cases=sh.load(['runs/journal/benchmark_3s/*.json'],['runs/benchmark/labels_pred/*.json'],['runs/benchmark/labels_onset/*.json'],3,3)
    assert len(cases)==168 and sum(len(c['y']) for c in cases)==20804
    methods=[('s_ttc','TTC'),('s_thw','THW'),('s_rss','RSS'),('s_ncf_decay','NC Field'),('s_ttc_qtp','TTC+QTP'),('ours','本文方法')]
    cs=[blue,gold,green,purple,slate,red];ls=['-','--',':','-.','--','-']
    names=[n for _,n in methods]
    per,avg,usable=sh.evaluate(cases,.1,5.,methods)
    pooled=[]
    for m in names:
        records=list(per[m].values())
        n=sum(r['n_intervals'] for r in records)
        hits=sum(round(r['n_intervals']*r['TTW_hit']) for r in records)
        advance=sum(r['TTW']*r['n_intervals'] for r in records)
        pooled.append(dict(model=m,n_intervals=n,hits=hits,hit_rate=hits/n,TTW=advance/n,conditional=advance/hits if hits else np.nan))
        # No conditional mean exists in a dataset with zero early detections.
        for r in records:
            if r['TTW_hit']==0:r['TTW_cond']=np.nan
        avg[m]['TTW_cond']=np.nanmean([r['TTW_cond'] for r in records])
    table(pooled,'early_warning')
    table([dict(model=m,dataset=d,**r) for m in names for d,r in {**per[m],'Macro':avg[m]}.items()],'risk')
    fig,ax=plt.subplots(1,4,figsize=(12,3));fig.subplots_adjust(wspace=.31)
    for j,ds in enumerate(dslist):
        a=ax[j]
        cc=[c for c in cases if c['dataset']==ds]
        y=np.concatenate([c['y'] for c in cc])
        a.plot([0,1],[0,1],lw=.7,ls=':',color='black')
        for (k,name),color,l in zip(methods,cs,ls):
            v=np.concatenate([c['scores'][k] for c in cc])
            x,b,_=roc_curve(y,v)
            a.plot(x,b,ls=l,color=color,lw=1.6 if k=='ours' else 1.15,label='%s  %.3f'%(name,roc_auc_score(y,v)))
        grid(a,'误报率','检出率' if j==0 else None,'('+chr(97+j)+') '+ds,axis='both')
        a.set(xlim=(0,1),ylim=(0,1),xticks=[0,.25,.5,.75,1]);a.legend(loc='lower right',fontsize=7.6,labelspacing=.23,handlelength=1.7,frameon=True,edgecolor='none',framealpha=.87,borderpad=.2)
    save(fig,'holdout_roc_zh')
    fig,ax=plt.subplots(1,4,figsize=(13,2.9));fig.subplots_adjust(wspace=.32)
    for a,k,title in zip(ax,['TPR','FPR','TTW','TDCR'],['(a) 风险帧检出率','(b) 非风险帧误报率','(c) 平均提前量 / s','(d) 连续预警覆盖率']):
        bars(a,[avg[m][k] for m in names],names,cs,2,36)
        grid(a,title=title)
    save(fig,'holdout_metrics_zh')
    fig,a=plt.subplots(figsize=(5.5,3.3))
    for i,m in enumerate(names):
        x,y=pooled[i]['hit_rate'],pooled[i]['conditional']
        a.scatter(x*100,y,s=48,c=cs[i])
        a.annotate(m,(x*100,y),xytext=[(-7,-2),(-7,-5),(6,4),(6,3),(6,4),(-6,6)][i],textcoords='offset points',ha='right' if i in (0,1,5) else 'left',fontsize=9)
    a.margins(x=.22,y=.18);grid(a,'提前预警区间占比 / %','命中区间平均提前量 / s',axis='both')
    save(fig,'holdout_ttw_zh')
    fig,ax=plt.subplots(4,1,figsize=(9,6.9));fig.subplots_adjust(hspace=.74)
    chosen=[]
    for j,ds in enumerate(dslist):
        a=ax[j]
        c=next(c for c in cases if c['dataset']==ds and c['y_onset'].any() and not c['y_onset'][0])
        t=np.arange(len(c['y']))*.08
        for l,r in sh.intervals(c['y_onset']):a.axvspan(t[l],t[r]+.08,fc='#f4d6cc')
        for i in (0,3,4,5):
            k,name=methods[i]
            a.plot(t,c['scores'][k],color=cs[i],ls=ls[i],lw=1.3)
        a.set_title(f"({chr(97+j)}) {ds}   记录 {c['recording']}   车辆 {c['ego']}",fontsize=10)
        upper=max(c['scores'][methods[i][0]].max() for i in (0,3,4,5))
        a.set(xlim=(0,10),ylim=(-.03*upper,1.08*upper))
        a.yaxis.set_major_locator(MaxNLocator(4))
        grid(a,'时间 / s' if j==3 else None,'风险分值')
    key(fig,[names[i] for i in (0,3,4,5)]+['冲突代理区间'],[line(cs[i],ls[i]) for i in (0,3,4,5)]+[Patch(color='#f4d6cc')])
    save(fig,'holdout_timeline_zh')

def phase():
    ds=[get(s,i) for s in dslist for i in range(3)]
    names=[f"{d['ds']}  {d['e']}" for d in ds]
    fig,a=plt.subplots(figsize=(9,4))
    for i,d in enumerate(ds):phasebar(a,d,11-i,.68)
    a.set(yticks=np.arange(11,-1,-1)+.34,yticklabels=names,ylim=(-.1,11.8),xlabel='时间 / s',xticks=np.arange(11))
    phasekey(fig)
    save(fig,'fig_extra_phase_timeline_zh')
    fig,ax=plt.subplots(1,4,figsize=(10,2.75),sharey=True);fig.subplots_adjust(wspace=.2)
    fig2,ax2=plt.subplots(1,4,figsize=(10,2.75),sharey=True);fig2.subplots_adjust(wspace=.22)
    labels=json.load(open('runs/kg_cases/labels_compound.json',encoding='utf8'))
    frames=[];sensitivity=[];actions=[]
    for j,s in enumerate(dslist):
        a=ax[j];b=ax2[j]
        rec=ds[3*j:3*j+3]
        for i,d in enumerate(rec):
            gate=[]
            for t,r in enumerate(d['rows']):
                gate.append(r['lrp']>.05)
                block=sum(gate[-3:])>=2
                haz=labels[s][f"r{d['r']}_{d['e']}"][str(r['f'])]['haz']
                floor=r['actions'][0][3]
                floor=floor if floor<=.5 else 0.
                frames.append(dict(dataset=s,recording=d['r'],ego=d['e'],frame=r['f'],phase=r['phase'],keep=r['p'],comfort=r['c'],emergency=r['u'],lrp=r['lrp'],budget=r['eps'],floor=floor,events='|'.join(r['events']),haz=int(haz),gate=int(block)))
                for act,v,kn,uk in r['actions']:
                    actions.append(dict(dataset=s,recording=d['r'],ego=d['e'],frame=r['f'],action=act['action_id'],kind=act['kind'],set=act['set_name'],a=act['a_long'],y=act['y_lat'],p=v,known=kn,unknown=uk))
        totals=np.zeros(3)
        for k in range(4):
            heights=np.array([(ph(d)==k).mean()*100 for d in rec])
            a.bar(range(3),heights,bottom=totals,color=phasec[k],width=.69)
            totals+=heights
        a.set_xticks(range(3),[str(d['e']) for d in rec]);a.set_ylim(0,100)
        grid(a,'车辆编号','帧占比 / %' if j==0 else None,'('+chr(97+j)+') '+s)
        sub=pd.DataFrame([r for r in frames if r['dataset']==s])
        xx=np.linspace(0,.2,101);res=[]
        for x in xx:
            v=np.maximum(sub.floor,x)+1e-12
            out=np.select([sub.keep<=v,sub.comfort<=v,sub.emergency<=v],[0,1,2],3)
            if abs(x-.05)<1e-6:print(s,'phase agreement',np.mean(out==np.concatenate([ph(d) for d in rec])))
            res.append(np.bincount(out,minlength=4)/len(out)*100)
            sensitivity.append(dict(dataset=s,epsilon=x,**dict(zip(phases,res[-1]))))
        b.stackplot(xx,np.array(res).T,colors=phasec[:4]);b.axvline(.05,lw=.9,c='black',ls='--')
        b.set(xlim=(0,.2),ylim=(0,100),xticks=[0,.05,.1,.15,.2])
        grid(b,'风险阈值 ε','帧占比 / %' if j==0 else None,'('+chr(97+j)+') '+s)
    phasekey(fig);phasekey(fig2)
    save(fig,'相态演化');save(fig2,'fig_extra_eps_sensitivity_zh')
    table(frames,'cases');table(actions,'actions');table(sensitivity,'sensitivity')
    v=pd.DataFrame(frames)
    print('cases',len(v),v.haz.sum(),v.phase.value_counts())
    y=v.haz.values.astype(bool)
    fig,ax=plt.subplots(1,2,figsize=(9.2,3.1));fig.subplots_adjust(wspace=.32)
    rates=[]
    for i,(kg,g) in enumerate([(0,0),(1,0),(0,1),(1,1)]):
        score=v.keep.to_numpy()
        alarm=score>np.maximum(v.budget if kg else .05,v.floor).to_numpy()+1e-12
        if g:alarm|=v.gate.astype(bool)
        rates.append(dict(kg=kg,gate=g,tpr=alarm[y].mean(),fpr=alarm[~y].mean()))
    table(rates,'gate')
    for j,(k,title) in enumerate([('tpr','(a) 冲突代理帧检出率'),('fpr','(b) 非冲突代理帧误报率')]):
        bars(ax[j],[r[k]*100 for r in rates],['无修正','仅预算','仅门控','双通道'],[slate,blue,gold,green],1)
        grid(ax[j],y='比例 / %',title=title)
    save(fig,'fig_gate_arms_zh')
if __name__=='__main__':
    for k in sys.argv[1:] or ['forecast','risk','phase']:globals()[k]()
