"""One illustration from the old 531/520 sequence, separate from the held-out tests."""
from fields import *
def plot():
    c=data('old531')
    xy,cv,p=c.pred[520]
    k=p[:8].argmax()
    t=np.arange(1,16)*.2
    a,b,d=cv[k].T
    sd=np.power(a*d-b*b,.25)
    q=np.array(json.loads((root/'region.json').read_text())['groups']['rounD']['q'])
    before=sd*np.sqrt(-2*np.log(.05))/q
    gt=np.array([c.tr[520][j].position for j in range(c.f+5,c.f+76,5)])
    err=np.linalg.norm(xy-gt,axis=-1)
    print('minADE',err.mean(1).min(),'minFDE',err[:,-1].min(), 'topADE',err[k].mean(),'scale',sd[-1]/before[-1])
    f=plt.figure(figsize=(width,2.31))
    a=f.add_axes([.004,.192,.33,.68])
    road(a,c,69,-60,16.8,11.55,scale=True,trail=False)
    for i in p[:8].argsort():
        if i==k:continue
        a.plot(*xy[i].T,lw=.85,c='#78E6FF',alpha=.95)
    for j in [3,6,9,12,14]:
        x,r,z=cv[k,j]
        val,U=np.linalg.eigh([[x,r],[r,z]])
        angle=np.degrees(np.arctan2(*U[:,0][::-1]))
        a.add_patch(Ellipse(xy[k,j],*2*np.sqrt(val)*np.sqrt(-2*np.log(.05)),angle=angle,fc='#3C98F74D',ec='#A8DCFF',lw=.65,zorder=4))
    for v,col,ls in [(xy[k],ego,'-'),(gt,'white','--')]:
        a.plot(*v.T,color=col,ls=ls,lw=1.3,zorder=6,path_effects=[pe.withStroke(linewidth=2,foreground=ink)])
        a.plot(*v[-1],'o',ms=4,color=col,mec=ink,mew=.48,zorder=7)
    tag(a,.04,.96,'车辆 520')
    a.set_title('(a)   预测轨迹与逐时椭圆',fontsize=8.6,pad=6)
    a=f.add_axes([.410,.235,.236,.62])
    a.plot(t,before,color=gold,lw=1.3,marker='s',ms=3,markevery=3,label='原始尺度')
    a.plot(t,sd,color=teal,lw=1.3,marker='o',ms=3,markevery=3,label='校准后')
    a.fill_between(t,before,sd,color='#D0E4EF',zorder=-1)
    a.set(xlim=(0,3.1),ylim=(0,1.08),xlabel='预测时距 / s',ylabel='等效标准差 / m',xticks=[0,1,2,3],yticks=[0,.5,1])
    a.tick_params(pad=2);a.grid(axis='y');a.yaxis.labelpad=2;a.xaxis.labelpad=1.5
    a.legend(loc='upper left',handlelength=1.15,fontsize=7.4,handletextpad=.4,borderaxespad=.1)
    a.set_title('(b)   位置尺度校准',fontsize=8.6,pad=7)
    a=f.add_axes([.669,.192,.328,.68])
    orig=local(c)
    road(a,c,59,-41,36,24.9,heat=1,trail=False,scale=True)
    c.field=orig
    path(a,c,531)
    tag(a,.04,.96,'自车 531   原位 %.3f'%orig['raw'][1])
    a.set_title('(c)   全部邻车的保持场',fontsize=8.6,pad=6)
    f.legend(handles=[Line2D([],[],c=col,ls=ls,label=label) for col,ls,label in [(gold,'-','首选'),('#2F9EB1','-','其他候选'),(ink,'--','实测未来')]]+[Patch(fc='#A7CEF6',label='首选的 95% 椭圆')],loc='lower left',bbox_to_anchor=(.03,-.006),ncol=4,columnspacing=1.1,handlelength=1.38,handletextpad=.36)
    cb=f.colorbar(mpl.cm.ScalarMappable(cmap=cm,norm=Normalize(0,1)),cax=f.add_axes([.7,.099,.273,.029]),orientation='horizontal',ticks=[0,.25,.5,.75,1])
    cb.outline.set_visible(False);cb.ax.tick_params(labelsize=7.4,pad=1)
    save(f,'S4_forecast')
    pd.DataFrame(dict(time=t,before=before,after=sd,top_error=err[k])).to_csv(home/'S4_forecast.csv',index=False)
if __name__=='__main__':plot()
