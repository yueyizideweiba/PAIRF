"""Map and common-draw supplementary plates, drawn from the stored audit tables."""
from method import *
from road_study import road_map, sh, ts, turn
def plate():
    c=data('switch')
    df=pd.read_csv(home/'study/road.csv.gz')
    sub=df[(df.r==c.rid)&(df.e==c.e)&(df.f==c.f)]
    k=turn(c.tr[c.e],c.f)
    assert np.allclose(sub.k,k)
    region=road_map()
    f,ax=plt.subplots(2,3,figsize=(width,4.60))
    f.subplots_adjust(left=.006,right=.994,top=.926,bottom=.098,wspace=.036,hspace=.18)
    for i,curv in enumerate([None,[k]]):
        xy,theta=geometry([c.obj],np.arange(76)/25,curv)
        for j,act in enumerate([0,1,3]):
            a=ax[i,j];x=xy[0,0,act]; y=theta[0,0,act,-1] if i else c.yaw
            road(a,c,71,-62,20,16,actor=False)
            for row in sh.get_parts(region):
                for line in [row.exterior,*row.interiors]:
                    a.plot(*line.xy,color='white',alpha=.86,lw=.64,zorder=2)
            panel(a,('('+chr(97+i*3+j)+')   '+('直线' if not i else '圆弧')+'  '+['保持','制动 2 m/s²','制动 6 m/s²'][j]))
            for pid,col in [(76,plum),(80,target),(77,ego)]:
                s=c.cur[pid];e=pid==77
                positions=x if e else np.array([c.tr[pid][t].position for t in range(c.f,c.f+76)])
                yaw=y if e else c.tr[pid][c.f+75].yaw
                a.plot(*positions.T,ls='--' if not e else '-',color=col,lw=1.3,zorder=6,path_effects=[pe.withStroke(linewidth=1.9,foreground=ink)])
                car(a,positions[-1],yaw,s.dimensions[0],s.dimensions[2],col)
            valid=sh.intersects_xy(region,*x.T)
            a.scatter(*x[~valid].T,fc='#F45C39',ec='white',lw=.38,s=9,zorder=12)
            raw=np.array([[(*c.tr[76][t].position,c.tr[76][t].yaw) for t in range(c.f+1,c.f+76)]])
            gap=sat_margin([c.obj],[c.cur[76]],raw,ts,curv)[0,0,act]
            tag(a,.025,.96,'与 76 接触' if gap<=0 else '与 76 未接触',color='#FFBB92' if gap<=0 else 'white')
            tag(a,.025,.145,'车心越界' if not valid.all() else '车心在界内')
    f.legend(handles=[Line2D([],[],color=q,ls=ls,label=t) for q,ls,t in [(gold,'-','自车 77'),(blue,'--','后车 76'),(teal,'--','静止车 80')]]+
             [Line2D([],[],color=grey,marker='o',ls='',mfc=red,mec=red,label='越界点')],loc='lower center',ncol=4,bbox_to_anchor=(.5,.001))
    save(f,'S5_paths')
def cancellation():
    p=home/'study'
    df=pd.read_csv(p/'cancellation.csv')
    d=df[(df.f==2447)&(df.object==65)&(df.delay==1.1)&(df.a==2)&(df.r==13)].iloc[0]
    m=np.array([[1-d.base-d.H,d.H],[d.B,d.after-d.H]])
    assert np.allclose(m.sum(1)[1],d.base) and np.allclose(m.sum(0)[1],d.after)
    f,ax=plt.subplots(1,3,figsize=(width,2.3))
    f.subplots_adjust(left=.091,right=.98,top=.833,bottom=.226,wspace=.55)
    a=ax[0]
    a.imshow([[0,1],[2,3]],aspect='auto',cmap=mpl.colors.ListedColormap(['#E6ECF4','#F7B298','#92DACF','#A3C7E9']))
    for i,j in np.ndindex(2,2):
        a.text(j,i,[['均未接触','新增 H'],['消除 B','均接触']][i][j]+'\n'+f'{m[i,j]:.4f}',ha='center',va='center',fontsize=8.2)
    a.set(xticks=[0,1],yticks=[0,1],xticklabels=['未接触','接触'],yticklabels=['未接触','接触'],xlabel='制动 4 m/s²',ylabel='匀速保持')
    a.tick_params(length=0)
    panel(a,'(a)   车 65 的配对分值')
    a=ax[1]
    for lab,marker,col in [('inD','s',blue),('rounD','o',teal),('highD','D',red),('exiD','^',gold)]:
        q=df[df.ds==lab]
        a.scatter(q.G,q.H,marker=marker,s=10,fc='none',ec=col,lw=.65,label=lab)
    a.axhline(.02,ls=':',color=grey,lw=.7)
    a.axvline(.02,ls=':',color=grey,lw=.7)
    a.set(xticks=[-1,-.5,0],yticks=[0,.1,.2,.3],xlim=(-1,.08),ylim=(0,.37),xlabel='净增量 H - B',ylabel='新增分值 H')
    a.legend(ncol=2,loc='upper left',bbox_to_anchor=(-.05,1.04),columnspacing=.28,handlelength=1,handletextpad=.2,fontsize=7.6)
    panel(a,'(b)   净增量未超限的反例')
    a=ax[2]
    x=pd.read_csv(p/'delays.csv.gz').query('n==2').groupby('rule')[['new','contact']].sum().loc[['scene','net','event']]
    a.bar(range(3),x.contact,fc='#83B7DC',ec=blue,lw=.65,width=.61)
    a.bar(range(3),x.new,fc='#EB906A',ec=red,lw=.65,width=.61)
    for j,(n,v) in enumerate(x.values):
        a.text(j,v+11,str(v),ha='center',fontsize=8)
        a.text(j,43,str(n),ha='center',fontsize=8)
    a.set(xticks=range(3),xticklabels=['场景','净增量','新增量'],yticks=[0,100,200,300,400],ylim=(0,497),ylabel='决策时刻数')
    panel(a,'(c)   接触及对象新增')
    for a in ax:a.tick_params(pad=2);a.xaxis.labelpad=2;a.yaxis.labelpad=2
    save(f,'S6_transitions')
if __name__=='__main__':plate()
