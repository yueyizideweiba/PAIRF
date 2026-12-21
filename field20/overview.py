from symbols import keylines
from plates import *
def overview():
    c=get(T)
    # Obtain each annotation from the same case and policy as the manuscript.
    score=c.tab.w.to_numpy()
    introduced=c.tab.h.to_numpy()
    valid=c.tab.road.to_numpy()
    daily,emergency=[score[valid&mask].min() for mask in (m.comfort,True)]
    assert c.sel==16 and c.ref==16 and valid[17]
    assert score[17]>.05>=score[16] and emergency<=.05<daily
    assert np.argmin(np.where(valid,score,np.inf))==16
    f=plt.figure(figsize=(width,3.44))
    a=f.add_axes([0,0,1,1]);a.set(xlim=(0,500),ylim=(0,248));a.axis('off')
    cols=['#a5d2ea','#a5d8c7','#f0bf96']
    def txt(x,y,s,size=9,co=ink):
        a.text(x,y,s,va='center',ha='center',fontsize=size,color=co,zorder=9)
    def panel(x,y,w,h,col,edge=ink):
        a.add_patch(Rectangle((x,y),w,h,facecolor=col,edgecolor=edge,lw=.57))
    def arr(x,y,u,v):
        a.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=8,shrinkA=.2,shrinkB=.5,color=ink,lw=.92,zorder=11))
    for j,x in enumerate([2,173,344]):
        col=cols[j]
        panel(x,23,154,222,shade(col,.79),'#748899')
        panel(x,224,154,21,col)
        txt(x+77,234,['(a) 预测与动作条件风险场','(b) 剩余风险与能力分级','(c) 逐车核查与动作选择'][j],9.35)
        view=f.add_axes([(x+5)/500,129/248,144/500,90/248])
        mapview(view,c,[92,-33],14.8)
        if j==0:
            branch=c.pred[557]
            for n in np.argsort(branch[2][:8]):
                if branch[2][n]>0:track(view,np.vstack([c.cur[557].position,branch[0][n]]),cyan,'-',.48+1.25*branch[2][n],False)
        elif j==1:
            d=np.load(m.out/'layer557.npz');paint(view,d['x'],d['z'],d['ex'][0])
            for k in range(20):
                if c.tab.road[k]:track(view,c.xy[1,k],WHT,':',.65,False)
            track(view,c.xy[1,16],ego,'-',1.15)
        else:
            track(view,c.xy[1,17],coral,'--',1.2)
            track(view,c.xy[1,16],ego,'-',1.25)
            track(view,c.xy[1,17],coral,'--',.9)
        actor(view,c,c.e,(-8,-17));actor(view,c,557,(2,16))
        for start,line,text,col,style in [[(21,26,'557 号车候选轨迹',cyan,'-')],[(10,17,'候选',WHT,':'),(66,19,'最低分动作',ego,'-')],[(9,18,'组合',coral,'--'),(70,18,'纯转向',ego,'-')]][j]:
            a.plot([x+start,x+start+line],[119,119],lw=1.45,color=col,ls=style,path_effects=[pe.withStroke(linewidth=2.3,foreground=ink)])
            a.text(x+start+line+5,119,text,fontsize=8.1,va='center',color=ink)
        for r,y in enumerate([91,63,35]):
            panel(x+7,y-9,140,18,shade(col,.25) if r==2 else '#ffffff')
            txt(x+77,y,[
                ['历史状态与道路几何','八条候选与失配分支',f'保持风险分值　{score[0]:.3f}'],
                [f'舒适集最小值　{daily:.3f}',f'紧急集最小值　{emergency:.3f}','仅紧急集达标（0.050）'],
                [f'组合　{score[17]:.3f} / {introduced[17]:.3f}',f'转向　{score[16]:.3f} / {introduced[16]:.3f}','仅纯转向达标']
            ][j][r],8.8)
            if r<2:arr(x+77,y-9,x+77,y-18.5)
        if j!=2:arr(x+154,70,x+171,70)
    a.plot([421,421,336,np.nan,164,79],[23,9,9,np.nan,9,9],lw=.73,c=ink);arr(79,9,79,23)
    panel(167,1,166,15,'white','none');txt(250,9,'下一时刻更新观测，重新评估候选动作',8.5)
    save(f,'overview3')
def tier():
    c=get(X)
    fig,ax=layout(1,3,2.25,.23,.23,gap=.027)
    for l,a in enumerate(ax[0]):
        header(a,['(a) 保持运动方向','(b) 舒适动作集','(c) 紧急动作集'][l])
        mapview(a,c,[62,-27],16)
        lanes(a,c)
        ok=c.tab.road.to_numpy()&[np.arange(20)==0,m.comfort,True][l]
        chosen=np.where(ok,c.tab.w,np.inf).argmin()
        print('tier',l,chosen,c.tab.w[chosen],flush=True)
        for k in np.where(ok)[0]:track(a,c.xy[0,k],white,':',.8,False)
        track(a,c.xy[0,chosen],ego,'-',1.58);a.lines[-1].set_zorder(10)
        pos=c.cur[95].position
        pred=c.pred[95]
        track(a,np.vstack([pos,pred[0][np.argmax(pred[-1][:-1])]]),cyan,'--',1.12)
        actor(a,c,c.e,(-29,9));actor(a,c,95,(23,7))
        note(a,.05,.9,'最低值 %.3f'%c.tab.w[chosen],size=8.4)
    keylines(fig,[('集内最低风险动作',ego,'-'),('其他候选',white,':'),('95 号车首选预测',cyan,'--')])
    save(fig,'tier3')
if __name__=='__main__':
    from redraw import current
    get=current
    overview();tier()
