"""Original case replays. Same estimation procedure, separate from the evaluation set."""
from fields import *
def casesheet(vehicles,filename):
    H=6.66
    f,ax=plt.subplots(4,3,figsize=(width,H),gridspec_kw=dict(height_ratios=[1,1,.72,.76]))
    f.subplots_adjust(left=.099,right=.986,top=.945,bottom=.10,wspace=.177,hspace=.29)
    rows=[]
    for j,number in enumerate(vehicles):
        c=data('old'+str(number))
        old=local(c)
        for i,k in enumerate((1,4)):
            a=ax[i,j];x,z=c.center
            ratio=a.get_position().width*width/(a.get_position().height*H)
            hx={157:46,531:45,433:47,148:42,908:48}[number]
            road(a,c,x,z,hx,hx/ratio,heat=k,trail=False,scale=True)
            tag(a,.034,.95,'原位 %.3f'%c.field['raw'][k])
            if not i:
                a.set_title(f"({chr(97+j)})  {c.ds}  {c.rid:02d} / {number}",fontsize=8.7,pad=6)
            else:
                path(a,c,c.e,c.row['selected'],0)
                path(a,c,c.p)
            if not j:a.set_ylabel(['保持风险','受限剩余风险'][i],labelpad=8)
        c.field=old
        z=[]
        for r in c.series:
            q=choose(r['pair'])
            w=q['risk'].max(0)
            ae=np.min(w);ag=np.min(w[q['transfer']<=.02])
            z.append([r['frame'],w[0],ae,ag,r['selected']*2])
        t,b,e,g,dec=np.array(z).T
        for v in z:rows.append([c.ds,c.rid,c.e,c.f,*v])
        a=ax[2,j];t0=t[0];t=(t-t0)/25
        a.plot(t,b,lw=1.3,c=red,label='保持')
        a.plot(t,g,lw=1.2,c=blue,label='受限最小值')
        a.fill_between(t,b,g,fc='#C0D6E7',alpha=.74)
        a.axvline((c.f-t0)/25,color=grey,ls=':',lw=.85)
        a.axhline(.05,color=grey,ls='--',lw=.8)
        a.set(xlim=(0,10),ylim=(-.04,1.04),xticks=[0,2,4,6,8,10],yticks=[0,.5,1])
        a.grid(axis='y')
        a.set_xlabel('窗口时间 / s',labelpad=1.0)
        a.tick_params(pad=1.2)
        if not j:a.set_ylabel('原位分值',labelpad=2)
        a=ax[3,j]
        for k,col in [(c.e,gold),(c.p,teal)]:
            seq=np.array([c.tr[k][fr].position for fr in range(int(t0),int(t0)+250) if fr in c.tr[k]])
            a.plot(*seq.T,color=col,lw=1.4)
            a.scatter(*c.cur[k].position,color=col,s=18,edgecolors='white',lw=.52,zorder=4)
        if c.ds=='highD':a.invert_yaxis()
        a.grid();a.tick_params(pad=1.3)
        a.set_xlabel('X / m',labelpad=1.1)
        a.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        a.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        if not j:a.set_ylabel('Y / m',labelpad=1.8)
        a.text(.98,.95,f'{c.e} / {c.p}',transform=a.transAxes,ha='right',va='top',fontsize=7.7,bbox=dict(fc='white',ec='none',alpha=.76,pad=1.))
    f.legend(handles=[Line2D([],[],c=col,label=t) for col,t in [(red,'保持'),(blue,'受限最小值'),(gold,'自车'),(teal,'邻车')]],loc='lower left',ncol=4,bbox_to_anchor=(.02,.007),columnspacing=1,handlelength=1.35,handletextpad=.35)
    cb=f.colorbar(mpl.cm.ScalarMappable(cmap=cm,norm=Normalize(0,1)),cax=f.add_axes([.666,.029,.31,.013]),orientation='horizontal',ticks=[0,.25,.5,.75,1])
    cb.outline.set_visible(False);cb.ax.tick_params(labelsize=7.5,pad=1)
    f.text(.639,.034,'分值',ha='right',va='center',fontsize=7.7)
    save(f,filename)
    pd.DataFrame(rows,columns='dataset recording ego shown frame R0 Ae Ag selected'.split()).to_csv(home/(filename+'.csv'),index=False)
if __name__=='__main__':
    casesheet([157,531,433],'S2_round')
    casesheet([908,148,433],'S3_roads')
