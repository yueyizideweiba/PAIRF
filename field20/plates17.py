"""Actual aerial layers for rounD and registered public vector road layers. Run in risk_avoidability."""
from plates5 import *
from framework17 import savefig
from symbols import keylines
import os
from pathlib import Path
D=Path(__file__).resolve().parent/'study/x17'
def ring():
    c=current(('rounD',21,556,21269))
    sep=np.array([gap(c,557,k,0) for k in [16,17]])
    t=int(np.where(sep[1]<=0)[0][0])
    assert sep[0].min()>0
    print('first',t,sep[:,t],sep.min(1))
    f,ax=layout(1,3,2.54,.30,.27,gap=.05)
    for j,a in enumerate(ax[0,:2]):
        k=16+j
        loc=c.xy[0,k,t]
        p=c.gt[557][t,:2]
        print(j,'ego',loc,'rear',p,'front',c.gt[555][t,:2])
        header(a,['(a) 仅转向','(b) 同向转向并制动'][j]+'    %.2f s'%((t+1)*.04))
        mapview(a,c,[86.9,-29.5],12.75)
        for v in (556,557):
            path=np.vstack((c.cur[v].position,(c.gt[557][:t+1,:2] if v==557 else c.xy[0,k,:t+1])))
            track(a,path,[ego,cyan][v==557],['-','--'][v==557],1.52,False)
            a.scatter(*path[0],s=15,c=ego if v==556 else cyan,edgecolor=ink,linewidth=.5,zorder=12)
        border='#ff664a' if j else WHT
        actor(a,c,c.e,(-1,24),pos=loc,yaw=c.yaw[0,k,t],edge=border)
        actor(a,c,557,(15,-19),pos=p,yaw=c.gt[557][t,2],edge=border)
        for v in (555,558,559,560):
            z=c.gt[v][t,:2]
            if a.get_xlim()[0]<z[0]<a.get_xlim()[1] and a.get_ylim()[0]<z[1]<a.get_ylim()[1]:
                actor(a,c,v,({558:(-22,-11),560:(14,-15),559:(16,14)}.get(v,(0,14))),pos=z,yaw=c.gt[v][t,2],co=aux)
        scale(a,12.75,4)
    a=ax[0,2]
    pos=a.get_position()
    a.set_position([pos.x0+.046,pos.y0+.102,pos.width-.067,pos.height-.12])
    header(a,'(c) 与后车 557 的投影间隙')
    for v,col,lab,ls in zip(sep,['#006893','#ae4421'],['仅转向','转向并制动'],['-','--']):
        a.plot(.04*np.arange(1,t+2),v[:t+1],color=col,label=lab,lw=1.45,ls=ls)
        a.scatter((t+1)*.04,v[t],color=col,s=18,zorder=10)
    a.set(xlim=(0,3.12),xticks=[0,1,2,3],xlabel='预测时距 / s',ylim=(-.38,np.ceil(sep.max())+.3))
    a.xaxis.label.set_size(8.25);a.tick_params(labelsize=8,pad=2,length=2)
    a.axhline(0,color='#414d56',lw=.73);a.spines[['top','right','bottom']].set_visible(False)
    a.grid(axis='y',color='#d7e0e7',linewidth=.52)
    a.text(-.075,1.04,'m',fontsize=8,transform=a.transAxes)
    a.legend(frameon=False,fontsize=8,loc='lower left',bbox_to_anchor=(-.05,.05))
    keylines(f,[('自车 556 假设路径',ego,'-'),('后车 557 实测轨迹',cyan,'--')],x=.327,y=.14,sz=8.25)
    savefig(f,'ring17')
def sweep():
    z=pd.read_csv(D/'locked_sweep.csv').query('model=="locked" and cost==.008').sort_values('budget')
    f,ax=plt.subplots(1,2,figsize=(width,2.05))
    f.subplots_adjust(left=.086,right=.983,top=.853,bottom=.36,wspace=.36)
    for a,col,title in zip(ax,['changed','hits'],['(a) 自车改变动作','(b) 回放中发生接触']):
        header(a,title)
        a.set_xlim(0.4,10.55);a.set_xticks([1,2.5,5,7.5,10],['1','2.5','5','7.5','10'])
        a.set_xlabel('风险预算 / %',fontsize=8.25,labelpad=1.2)
        for g,co,mk,ls,lab in zip(['main','held','extra'],['#143f77','#b5481e','#0e806e'],['o','s','^'],['-','--','-.'],['主样本','留出地点组','追加录像']):
            b=z[z.group==g];assert len(b)==5
            a.plot(b.budget*100,100*b[col]/b.n,marker=mk,ls=ls,ms=4.35,color=co,lw=1.47,label=lab)
        a.spines[['right','top']].set_visible(False)
        a.grid(axis='y',color='#d7e0e7',linewidth=.52)
        a.tick_params(length=2,labelsize=8.05,pad=2)
        if col=='changed':a.set(ylim=(3,14.5),yticks=[4,7,10,13])
        else:a.set(ylim=(.8,3.55),yticks=[1,1.75,2.5,3.25])
        a.set_ylabel(('干预' if col=='changed' else '接触')+'比例 / %',fontsize=8.3,labelpad=2)
    f.legend(*ax[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.51,.059),frameon=False,ncol=3,fontsize=8.1)
    savefig(f,'sweep17')
if __name__=='__main__':sweep();ring()
