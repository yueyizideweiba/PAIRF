"""Direct checks of the location holdout and feedback scenarios, with no fitted curves."""
from art import *
study=home/'study'
def sites():
    tab=pd.read_csv(study/'validation.csv')
    d=pd.read_csv(study/'by_site.csv')
    f,ax=plt.subplots(1,3,figsize=(width,2.52),gridspec_kw={'width_ratios':[1,1,1.15]})
    f.subplots_adjust(top=.868,bottom=.21,left=.134,right=.976,wspace=.68)
    for j,a in enumerate(ax):
        a.set_xlim(-.02,1.03)
        a.set_xticks([0,.25,.50,.75,1],['0','.25','.50','.75','1'])
        a.grid(axis='x')
        a.tick_params(axis='y',length=0,pad=3)
        a.set_title(['(a)  原位 AP','(b)  空间 AP','(c)  新地点 AP'][j],size=8.8,pad=6)
        if j<2:
            src=tab.query("metric=='ap' and split==@name",local_dict={'name':['original','grid'][j]}).set_index('method')
            keys=['path','conditional','ru']+(['SafeBaseline'] if j==0 else ['drift','gssm'])
            for k,m in enumerate(keys):
                s=src.loc[m];co=teal if m=='path' else blue
                a.plot([s.lo,s.hi],[k,k],color=co,lw=1.15)
                a.plot(s.val,k,'o',c=co,ms=4)
                a.text(s.val,k-.27,f'{s.val:.3f}',ha='center',va='center',color=co,fontsize=7.7)
            a.set_yticks(range(len(keys)),['PAIRF','GLR-C','Ru-Prob']+(['GSSM'] if j==0 else ['DRIFT-PDE','GSSM']))
            a.set_ylim(len(keys)-.55,-.69)
        else:
            for k,s in d.iterrows():
                if pd.isna(s.path):
                    a.text(.48,k,'无正例',ha='center',va='center',color=grey,fontsize=7.6)
                    continue
                a.plot([s.conditional,s.path],[k,k],c=grey,lw=.75)
                for m,co,mark in [('conditional',blue,'s'),('path',teal,'o')]:
                    a.plot(s[m],k,marker=mark,ls='',ms=4,c=co,mec='white',mew=.35,clip_on=False)
            a.set_yticks(d.index,[f'{r.ds} {r.loc}' for r in d.itertuples()])
            a.set_ylim(len(d)-.55,-.55)
    f.text(.015,.028,'前两图为点估计和按录像重抽的 95% 区间',size=8)
    f.legend(handles=[Line2D([],[],marker=m,ls='',ms=4,c=co,label=t) for t,co,m in [('GLR-C',blue,'s'),('PAIRF',teal,'o')]],
             ncol=2,loc='lower right',bbox_to_anchor=(.993,-.02),handletextpad=.15,columnspacing=.9)
    save(f,'10_locations')

def feedback():
    v=pd.read_csv(study/'feedback.csv')
    u=pd.read_csv(study/'profiles.csv.gz')
    f,ax=plt.subplots(2,3,figsize=(width,3.48),sharex=True)
    f.subplots_adjust(left=.106,bottom=.207,right=.983,top=.875,wspace=.29,hspace=.25)
    for j,name in enumerate(['(a)  自车加速度 / (m/s²)','(b)  前向净距 / m','(c)  后向净距 / m']):
        ax[0,j].set_title(name,fontsize=8.65,pad=5)
    for i,(case,delay) in enumerate([(2,.7),(1,1.1)]):
        for j,k in enumerate(['a','gap_front','gap_rear']):
            a=ax[i,j]
            a.set(xlim=(0,5),xticks=range(6))
            a.grid(axis='y')
            if j:a.axhline(0,color=ink,lw=.7,ls=':')
            if j==0:a.set_ylabel(['短延迟','长延迟'][i],labelpad=4)
            for pol,co,ls in [('selected',blue,'--'),('idm',red,':'),('hybrid',teal,'-')]:
                mask="case==@case and delay==@delay and lag==.8 and policy==@pol"
                d=u.query(mask);s=v.query(mask).iloc[0]
                t=np.r_[0,d.t]
                y=np.r_[[0,12,8][j],d[k]]
                if (s.front and j==1) or (s.rear and j==2):
                    t=np.r_[t,s['first']];y=np.r_[y,0.]
                    a.scatter(s['first'],0,marker='x',s=24,c=co,lw=1,zorder=6)
                a.plot(t,y,c=co,ls=ls,lw=1.28 if pol!='idm' else 1.65)
            if i:a.set_xlabel('时间 / s',labelpad=1)
    f.legend(handles=[Line2D([],[],ls=ls,c=co,label=t) for ls,co,t in [('--',blue,'PAIRF'),(':',red,'IDM'),('-',teal,'PAIRF 加跟驰预制动')]]+
             [Line2D([],[],marker='x',ms=5,ls='',c=ink,label='首次接触')],ncol=4,loc='lower center',bbox_to_anchor=(.5,-.001),columnspacing=1.5)
    save(f,'legacy_11_feedback')
if __name__=='__main__':
    from validation_scenes import interactive,locations
    interactive();locations()
