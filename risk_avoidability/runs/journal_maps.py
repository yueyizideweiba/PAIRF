from journal_style import *
def scene(ax,d,i,wide=1,ratio=1.7,labels=False):
    r=d['rows'][i];f=r['f']
    e=d['e'];p=r['ids'][0];a=d['tr'][e][f]
    xy=np.array([a.position,d['tr'][p][f].position])
    center=xy.mean(0)
    hx=max(21,np.ptp(xy[:,0])*.65+7,np.ptp(xy[:,1])*.65*ratio+7)*wide
    mapview(ax,d,*center,hx,hx/ratio)
    for u,c in [(p,'#6cf3fb'),(e,'#ffc244')]:
        t=track(d,u,f,75,-60)
        ax.plot(*t.T,c=c,lw=1.4,ls='--' if u==p else '-')
        car(ax,d['tr'][u][f],c,labels)
def scenes():
    fig,ax=plt.subplots(2,2,figsize=(9.2,5.1));fig.subplots_adjust(wspace=.05,hspace=.24)
    for i,(s,j,t,label) in enumerate([('highD',2,33,'高速公路'),('inD',0,62,'城市路口'),('rounD',2,12,'环形交叉口'),('exiD',2,14,'匝道汇入')]):
        d=get(s,j);a=ax.flat[i]
        scene(a,d,t,1.32,1.94,True)
        a.set_title(f"({chr(97+i)}) {s}  {label}   帧 {d['rows'][t]['f']}")
    key(fig,['自车实测轨迹','邻车实测轨迹'],['#df9b1f',line('#199dac','--')])
    save(fig,'数据集场景')
    fig,ax=plt.subplots(3,3,figsize=(9.3,6.55));fig.subplots_adjust(wspace=.035,hspace=.08)
    for n,(s,j) in enumerate([('highD',0),('exiD',2),('rounD',2)]):
        d=get(s,j);i=peak(d)
        for a,k in zip(ax[n],['static','keep','best']):
            heat(a,d,j,i,k,zoom=.68 if not n else .92,aspect=1.48)
        ax[n,0].set_ylabel(f"{s}  {d['e']}")
    for a,t in zip(ax[0],['(a) 静止','(b) 保持当前速度','(c) 最低风险紧急动作']):a.set_title(t)
    colorbar(fig,[.918,.16,.012,.67])
    save(fig,'不同自车假设')
def paths(ax,d,i):
    r=d['rows'][i];f=r['f'];p=r['ids'][0];e=d['e']
    for u,col in [(e,blue),(p,red)]:
        v=track(d,u,f,75,-50)
        ax.plot(*v.T,color=col,lw=1.5,label='自车' if u==e else '邻车')
        ax.scatter(*d['tr'][u][f].position,c=col,s=22)
        xy,_,prob=d['pred'][f,u]
        ax.plot(*xy[prob[:-1].argmax()].T,color=col,ls=':',lw=2)
    if d['ds']=='highD':ax.invert_yaxis()
    grid(ax,'世界坐标 x / m','z / m',axis='both')
    ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(4))
def cases(s):
    fig,ax=plt.subplots(4,3,figsize=(11.4,8.8),gridspec_kw={'height_ratios':[1,1,.98,1]})
    fig.subplots_adjust(wspace=.33,hspace=.48)
    for j in range(3):
        d=get(s,j);i=peak(d)
        for a,k,lab in zip(ax[:2,j],['keep','best'],['保持','紧急']):
            heat(a,d,j,i,k,.64 if s=='highD' else .99,1.77)
            a.text(.025,.945,lab,fontsize=8,color='white',va='top',transform=a.transAxes,bbox=dict(fc='black',ec='none',alpha=.55,pad=1.5))
        ax[0,j].set_title(f"({chr(97+j)}) {s}  车辆 {d['e']}   帧 {d['rows'][i]['f']}",fontsize=10)
        a=ax[2,j]
        curve(a,d,j==0);a.axvline(timing(d)[i],c='#666666',lw=.75,ls=':')
        bar=a.inset_axes([0,1.02,1,.055]);phasebar(bar,d);bar.set_axis_off()
        paths(ax[3,j],d,i)
        if j:ax[3,j].set_ylabel('')
    colorbar(fig,[.92,.556,.01,.31])
    key(fig,['保持风险','舒适集最小值','紧急集最小值','阈值','自车实测','邻车实测','首选预测']+phname[:4],
        [blue,line(green,'--'),line(red,':'),line(slate,'-.'),blue,red,line(slate,':')]+[Patch(color=c) for c in phasec[:4]],cols=6)
    save(fig,s+'三行案例')
def predview(ax,d,p,f):
    xy,cov,pr=d['pred'][f,p];a=d['tr'][p][f];truth=track(d,p,f)
    top=pr[:-1].argmax()
    pts=np.vstack([xy[top],truth,a.position])
    mid=(pts.min(0)+pts.max(0))/2
    h=max(14,np.ptp(pts,axis=0).max()*.6+3)
    mapview(ax,d,*mid,h,13 if d['ds']=='highD' else h)
    for k in np.argsort(pr[:-1]):
        col='#ffcf4c' if k==top else '#82c7ff'
        for t in (4,9,14):
            xx,xz,zz=cov[k,t];ev,vec=np.linalg.eigh([[xx,xz],[xz,zz]])
            ax.add_patch(Ellipse(xy[k,t],*np.sqrt(np.maximum(ev,0))*4.895,angle=np.rad2deg(np.arctan2(*vec[::-1,0])),fc=col,ec=col,alpha=.16,lw=.55))
        ax.plot(*xy[k].T,c=col,lw=1.5 if k==top else .7,alpha=1 if k==top else .72,zorder=5)
    ax.plot(*truth.T,c='#63f6c5',lw=1.6,ls='--',zorder=6)
    car(ax,a,'#ffca43')
    return np.sqrt((cov[top,:,0]+cov[top,:,2])/2)
def prediction(s,j):
    fig,ax=plt.subplots(1,3,figsize=(10.8,3.05));fig.subplots_adjust(wspace=.34,bottom=.19)
    if s=='highD':
        plt.close(fig)
        fig,ax=plt.subplots(3,1,figsize=(7.8,7.4),gridspec_kw={'height_ratios':[1,1,1.1]})
        fig.subplots_adjust(hspace=.61)
    d=get(s,j);i=peak(d);r=d['rows'][i];p=r['ids'][0];f=r['f']
    sigma=predview(ax[0],d,p,f)
    ax[0].set_title(f'(a) {s}  邻车 {p} 的预测',fontsize=10)
    raw=sigma/np.array([CF.sigma_scale(cal,t,s) for t in range(15)])
    ax[1].plot(T,raw,c=gold,ls='--',label='校准前')
    ax[1].plot(T,sigma,c=blue,label='校准后')
    ax[1].fill_between(T,raw,sigma,color=blue,alpha=.12)
    ax[1].set_ylim(bottom=0);ax[1].legend()
    grid(ax[1],'预测时距 / s','等效标准差 / m','(b) 首选模态的不确定性')
    heat(ax[2],d,j,i,'keep',1 if s=='highD' else .79,3.8 if s=='highD' else 1.1)
    ax[2].set_title(f'(c) 保持动作风险场   帧 {f}',fontsize=10)
    colorbar(fig,[.913,.112,.01,.19] if s=='highD' else [.913,.2,.01,.65])
    key(fig,['首选轨迹','其他候选','实测未来','95% 等密度椭圆'],['#e6ad23','#6397c2',line(green,'--'),Patch(fc='#b7d3ec')])
    save(fig,'QTP预测与安全场_'+s)
def evolution():
    d=get('rounD',2)
    indices=sorted(int(x.stem.split('_')[-1]) for x in ROOT.glob('rounD_2_*.npz') if int(x.stem.split('_')[-1])!=peak(d))
    fig=plt.figure(figsize=(10,7.1));gs=fig.add_gridspec(3,3,height_ratios=[1.15,.87,.87],hspace=.54,wspace=.32)
    fig2,ax=plt.subplots(1,3,figsize=(9,3.55));fig2.subplots_adjust(wspace=.28)
    for j,i in enumerate(indices):
        a=fig.add_subplot(gs[0,j]);b=fig.add_subplot(gs[1,j]);c=ax[j]
        data=heat(a,d,2,i,'keep',.84)
        r=d['rows'][i];f=r['f'];s=d['tr'][d['e']][f]
        title=f"({chr(97+j)}) {timing(d)[i]:.2f} s  {phname[ph(d)[i]]}"
        a.set_title(title);c.set_title(title)
        theta=math.atan2(*s.velocity)
        rot=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
        for (act,v,*_),xy in sorted(zip(r['actions'],data['paths']),key=lambda t:-t[0][1]):
            pos=(np.vstack((s.position,xy))-s.position)@rot
            col=green if v<=.05 else red
            if act['kind']=='keep':col=slate
            b.scatter(act['a_long'],act['y_lat'],color=col,marker='s' if act['set_name']=='uc' else 'o',s=23,edgecolor='white',lw=.35)
            c.plot(*pos.T,color=col,lw=1.1 if v>.05 else 1.6,alpha=.85,ls='--' if col==slate else '-')
        b.set(xlim=(-.5,8.3),ylim=(-3.5,3.5))
        grid(b,'制动减速度 / (m/s²)','侧移目标 / m' if not j else None,axis='both')
        grid(c,'横向位移 / m','前向位移 / m' if not j else None,axis='both')
        c.set_xlim(-4,4)
    a=fig.add_subplot(gs[2,:]);curve(a,d,True)
    for i in indices:a.axvline(timing(d)[i],ls=':',c='black',lw=.85)
    colorbar(fig,[.915,.65,.01,.215])
    key(fig,['满足阈值','超出阈值','保持风险','舒适集最小值','紧急集最小值'],[Patch(color=green),Patch(color=red),blue,line(green,'--'),line(red,':')])
    key(fig2,['保持','满足阈值','超出阈值'],[line(slate,'--'),green,red])
    save(fig,'可规避集时序演化1');save(fig2,'可规避集时序演化2')
if __name__=='__main__':
    scenes();evolution()
    for s,j in zip(dslist,[0,0,2,2]):cases(s);prediction(s,j)
