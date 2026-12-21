from framework13 import *
from sklearn.metrics import average_precision_score as ap
study=V/'study'
def fmt(a):return '%.3f'%a
def fig4(x):
    f=plt.figure(figsize=(width,1.91))
    C=['#117466','#fee6b1','#f6c390','#f2ae9b','#a34840']
    for j,(i,fr,cap) in enumerate([(97,6736,'（a）路口  /  自车 97'),(556,21269,'（b）环岛  /  自车 556')]):
        d=x[(x.e==i)&(x.f==fr)].sort_values('action')
        assert len(d)==20 and d.road.all()
        z=(d.w.to_numpy()+d.wp.to_numpy()).reshape(5,4)*.5
        a=f.add_axes([.076+.48*j,.226,.394,.59])
        a.set(xlim=(0,4),ylim=(5,0),xticks=np.arange(4)+.5,yticks=np.arange(5)+.5,xticklabels=[0,2,4,6],yticklabels=['0','+1.8','-1.8','+3.5','-3.5'])
        a.tick_params(length=0)
        for s in a.spines.values():s.set_visible(False)
        for (row,col),v in np.ndenumerate(z):
            k=np.searchsorted([.05,.1,.25,.75],v)
            a.add_patch(Rectangle((col,row),1,1,fc=C[k],ec='white',lw=1.25))
            a.text(col+.5,row+.51,fmt(v),ha='center',va='center',c='white' if k in (0,4) else ink,size=8.5)
        a.add_patch(Rectangle((.018,.03),1.964,2.94,ec=ink,fc='none',lw=1.05,ls=(0,(4,1.6))))
        a.set_title(cap,pad=5,size=9.1)
        a.set_xlabel('制动幅值 b / (m/s²)',labelpad=1.6)
        if j==0:a.set_ylabel('横向限值 l / (m/s²)',labelpad=.1)
        assert (z<=.05).sum()==[10,1][j]
    savefig(f,'actions13')
def roll():
    c=Clip('round')
    f=plt.figure(figsize=(width,2.39))
    for i,p in enumerate([c.h[:,0].argmax(),c.score[:,0].argmax(),c.h[:,1].argmax()]):
        a=f.add_axes([.004+.333*i,.189,.324,.704])
        c.map(a,p,7.6,'print')
        a.set_title('（%s）第 %d 帧    %.2f s'%('abc'[i],c.lo+p,c.time[p]),size=8.4,pad=3)
        f.text(.165+.333*i,.136,'接触权重    %.3f / %.3f'%tuple(c.h[p]),ha='center',size=7.8)
    f.text(.006,.016,'两车暴露值的较大者',size=7.7)
    ax=f.add_axes([.207,.051,.332,.031])
    cb=mpl.colorbar.ColorbarBase(ax,cmap=hot,norm=Normalize(0,1),orientation='horizontal',ticks=[0,.2,.4,.6,.8,1])
    cb.outline.set_visible(False);ax.tick_params(labelsize=7.4,pad=.3,length=1)
    f.text(.582,.026,'权重顺序为 555 号货车 / 557 号后车',size=7.9)
    savefig(f,'rolling13')
def prediction():
    raw=pd.read_csv(study/'accuracy3.csv.gz')
    wide=pd.read_csv(study/'gated_summary5.csv').query("model=='wide'")
    vals=[]
    for site in [0,1]:
        v=[]
        for k in ['old','blind','map']:
            q=raw[(raw.site==site)&(raw.model==k)]
            assert len(q)==[41562,5641][site],raw.model.unique()
            v.append([q.off0.mean()*100,q.off1.mean()*100,q.ade1.mean(),q.fde1.mean()])
        d=wide[wide.site==site].iloc[0]
        v.append([d.raw_off*100/d.n,d.off*100/d.n,d.ADE,d.FDE]);vals.append(v)
    z=np.array(vals)
    np.savetxt(study/'prediction13.csv',z.reshape(-1,4),delimiter=',',header='before_pct,after_pct,ADE,FDE')
    f=plt.figure(figsize=(width,1.92))
    for j,title in enumerate(['（a）筛查前越界率 / %','（b）筛查后越界率 / %','（c）平均误差 / m','（d）终点误差 / m']):
        a=f.add_axes([.153+.218*j,.263,.18,.57])
        a.set_title(title,size=7.7,pad=4)
        a.set(ylim=(3.6,-.6),yticks=range(4),yticklabels=['原八模态','重训无道路','重训含道路','扩宽含道路'] if j==0 else ['']*4)
        a.set_xlim(*[(.0,3.7),(0,1.8),(.16,.32),(.57,1.035)][j])
        a.set_xticks([[0,1,2,3],[0,.8,1.6],[.18,.24,.30],[.6,.8,1]][j])
        a.tick_params(length=0,axis='y')
        a.grid(axis='x')
        for i in range(4):a.plot(z[:,i,j],[i-.11,i+.11],lw=1.1,c='#8c9dad',zorder=1)
        for k,(co,m) in enumerate([(blue,'o'),(red,'D')]):
            a.scatter(z[k,:,j],np.arange(4)+(k*2-1)*.11,s=18,c=co,marker=m,ec='white',lw=.38,label=['主样本（41 562）','留出地点（5 641）'][k],zorder=2)
    f.legend(*a.get_legend_handles_labels(),loc='lower center',ncol=2,handletextpad=.15,borderpad=.1)
    savefig(f,'predict13')
def pair(x):
    y=pd.concat([pd.read_csv(p) for p in (study/'v3').glob('*.rep.gz')])
    vals=[]
    for g in [x[~x.site],x[x.site],y]:
        q=g.iloc[::20]
        d=g[g.road&q.road.to_numpy().repeat(20)&(g.action!=0)]
        def calc(s):return ap(d.new,s)
        print('A',len(d),int(d.new.sum()))
        vals.append([calc(d.w-q.w.to_numpy().repeat(20)[(g.road&q.road.to_numpy().repeat(20)&(g.action!=0)).to_numpy()]),calc(d.g.clip(lower=0)),calc(d.h),calc((d.g.clip(lower=0)+d.gp.clip(lower=0))/2),calc((d.h+d.hp)/2)])
    z=np.array(vals);print(z.round(5))
    np.savetxt(study/'pair13.csv',z,delimiter=',',header='scene,per_vehicle,paired,buffered_vehicle,buffered_paired')
    f=plt.figure(figsize=(width,1.52))
    a=f.add_axes([.193,.18,.782,.645])
    a.set(xlim=(.745,.974),xticks=[.75,.8,.85,.90,.95],ylim=(4.45,-.5),yticks=range(5),yticklabels=['场景净增','逐车正净增','配对新增','逐车正净增＋缓冲','配对新增＋缓冲'])
    a.tick_params(length=0,axis='y');a.grid(axis='x')
    a.axhspan(2.5,4.45,fc='#ecf5f4',zorder=-1)
    for k,(co,m,t) in enumerate(zip([blue,teal,red],['o','s','D'],['主样本','留出地点','追加录像'])):
        a.plot(z[k],range(5),c=co,marker=m,lw=.82,ms=4,mec='white',mew=.4,label=t)
        for i,v in enumerate(z[k]):a.text(v+.003,i,'%.4f'%v,va='center',size=7.6,color=co)
    f.legend(*a.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,1.04),ncol=3,handletextpad=.45)
    f.text(.02,.87,'平均精度 AP',size=8.2)
    savefig(f,'added13')
def forest():
    rows=['primary','fresh','blind','mutual','novel_occluded','novel_aware','reserve_occluded','reserve_aware','dense_occluded','dense_aware']
    names=['基础交互','早缓行或晚让行','延迟通行或再启动','后车主动避让','随机间隙·跟驰','随机间隙·避让','反复判断·跟驰','反复判断·避让','短车距·跟驰','短车距·避让']
    stats=pd.read_csv(study/'nine/paired.csv').query("reference=='solo' and event=='hit'").set_index('group').loc[rows]
    counts=pd.read_csv(study/'nine/summary.csv').pivot(index='group',columns='strategy',values='any').loc[rows]
    assert (counts.protect==stats.after).all() and (counts.solo==stats.before).all()
    f=plt.figure(figsize=(width,2.7))
    a=f.add_axes([.445,.18,.417,.71])
    a.set(ylim=(9.5,-.5),xlim=(-1.6,.8),xticks=[-1.5,-1,-.5,0,.5],yticks=[],xlabel='接触率差值 / 百分点')
    a.xaxis.labelpad=2
    a.spines['left'].set_visible(False);a.grid(axis='x')
    a.axvline(0,c=ink,lw=.9,zorder=1)
    def txt(x,y,s,c=ink,ha='center',fs=8):
        a.text(x,y,s,va='center',ha=ha,transform=a.get_yaxis_transform(),clip_on=False,size=fs,c=c)
    for x,s in [(-.85,'场景组'),(-.511,'仅自车'),(-.318,'去新增项'),(-.127,'重选'),(.28,'接触减少'),(.866,'接触增加'),(1.17,'避免 / 新增')]:txt(x,-1.22,s,grey)
    for j,(_,r) in enumerate(stats.iterrows()):
        col=teal if r.delta_pp<0 else red
        if j in [0,1,4,5,8,9]:
            a.add_patch(Rectangle((-1.06,j-.5),2.38,1,transform=a.get_yaxis_transform(),ec='none',fc='#f1f5f8',clip_on=False,zorder=-2))
        txt(-1.04,j,names[j],ha='left')
        for x,v in zip([-.511,-.318,-.127],[r.before,counts['mean'].iloc[j],r.after]):txt(x,j,str(int(v)))
        a.errorbar(r.delta_pp,j,xerr=[[r.delta_pp-r.low],[r.high-r.delta_pp]],lw=1.1,capsize=2,ms=4.4,fmt='o',color=col,mec='white',mew=.55)
        txt(1.17,j,'%d / %d'%(r.avoided,r.added),col)
    savefig(f,'forest13')
if __name__=='__main__':
    for i in sys.argv[1:]:
        if i in ('pair','fig4'):globals()[i](pd.read_csv(study/'actions3.csv.gz'))
        else:globals()[i]()

