from symbols import keylines
from plates import *
from gate_check import b,PredictorQTP
from types import SimpleNamespace as Obj
def roadbranch(ds,r,e,t,i,six):
    if six:
        pp=next(Path('highD_inD_exiD_rounD/'+ds+'-dataset').rglob('%02d_recordingMeta.csv'%r)).parent
        net=PredictorQTP('runs/models/qtp.pt',horizon_s=3.,dt=.2,max_hist=12)
        cal=b.CF.load('runs/models/conformal_qtp.json')
        ctx=b.LA.build_window(ds,r,t,i,history_frames=12,future_frames=75,data_dir=str(pp.resolve()),config=b.C.load_config(),require_future=False).online_context()
        batch=b.CF.apply_to_batch(net.predict(ctx),cal,group=ds)[0];o=ctx.tracks[i][t]
        bg,ext=BG.load(ds,r,str(pp))
        xy=np.array([q.xy for q in batch.modes]); p=np.array([q.prob for q in batch.modes])
        df,cl,scale=rc.raw(ds,r)
        np.testing.assert_allclose(df.loc[i,t].values[:2],o.position)
        gt=df.loc[i].reindex(np.arange(t+1,t+76)).values[:,:2]
        assert np.isfinite(gt).all()
        c=Obj(ds=ds,rid=r,cur={i:o},e=-1,bg=bg,ext=ext)
    else:
        c=get((ds,r,e,t));o=c.cur[i];xy,_,p=c.raw[i];gt=c.gt[i][:,:2]
    q,valid=rc.gate(m.surface(ds,r),o,xy,p)
    assert valid is not None
    return c,xy,p[:len(xy)],q[:len(xy)],valid,gt
def plotroad(six=False):
    keys=[('rounD',17,247,8582,246),('rounD',13,66,2447,65)] if six else [('inD',13,324,22964,323),('rounD',12,287,13807,286)]
    f,ax=layout(2,3,4.08,.24,.225,gap=.025,space=.05)
    for j,key in enumerate(keys):
        c,xy,p,q,ok,gt=roadbranch(*key,six)
        i=key[-1];pos=c.cur[i].position
        pts=np.vstack([pos,xy.reshape(-1,2),gt]);pt=(pts.min(0)+pts.max(0))/2
        h=max(11.5,np.max(np.ptp(pts,axis=0)*[.54,.73])+3.7)
        print('road',key,ok.sum(),p.argmax(),q.argmax(),np.linalg.norm(xy[[p.argmax(),q.argmax()]]-gt[4::5],axis=-1).mean(1),flush=True)
        for k,a in enumerate(ax[j]):
            if j==0:header(a,['(a) 全部预测候选','(b) 通过路面筛查的候选','(c) 筛查前后与实测'][k])
            mapview(a,c,pt,h);lanes(a,c,'#fcf6ce')
            if k<2:
                for n in np.argsort(p):
                    if k and not ok[n]:continue
                    track(a,np.vstack([pos,xy[n]]),cyan if ok[n] else coral,'-' if ok[n] else '--',.9,False)
            else:
                for branch,col,ls in [(xy[p.argmax()],coral,'--'),(xy[q.argmax()],cyan,'-'),(gt,mint,':')]:
                    track(a,np.vstack([pos,branch]),col,ls,1.36)
            off=(21 if pos[0]<pt[0] else -21,17 if pos[1]<pt[1] else -17) if six else ((17,-21) if not j else (29,-4))
            if six:off=(26,-1) if j==0 else (-1,-22)
            actor(a,c,i,off,'目标'+str(i),ego)
            if k!=2:note(a,.04,.935,'%s　%d 条'%(key[0],sum(ok) if k else len(ok)))
            scale(a,h)
    keylines(f,[('行车区边界','#fcf6ce','-'),('越界候选',coral,'--'),('保留候选',cyan,'-'),('实测未来',mint,':')])
    save(f,'sixroad' if six else 'screen')
def focus(ex=False):
    f,ax=layout(2,3,4.64,.40,.22,gap=.023,space=.058)
    palette=LinearSegmentedColormap.from_list('hit',['#273274','#306ad4','#31bdd2','#85ddad','#ffdd75','#ff935a'])
    for j,(key,i) in enumerate([(X,95),(T,557)]):
        c=get(key)
        tabs=np.load(m.out/(('ex' if ex else 'focus')+str(i)+'.npz'))
        x,z=tabs['x'],tabs['z'];h=(x[-1]-x[0])/2;pt=np.array([np.mean(x),np.mean(z)])
        v=tabs['ex' if ex else 'v'];diff=v[-1]-v[-2]
        if ex:
            print('ex',i,v.max((1,2)),flush=True)
        for k,a in enumerate(ax[j]):
            if j==0:header(a,(['(a) 保持　风险场暴露值','(b) 组合　风险场暴露值','(c) 组合减保持'] if ex else ['(a) TUM 重叠峰值','(b) 本文累计接触权重','(c) 累计减峰值'])[k])
            mapview(a,c,pt,h)
            y=(v[k] if ex else v[k+1]) if k<2 else diff
            cc=palette if k<2 else LinearSegmentedColormap.from_list('diff',['#21ddff','#1d98da','#9a9c9e','#ffce4b','#ff603c'])
            low,high=(0,1) if k<2 else (-.2,.2)
            a.imshow(y,extent=(x[0]-.125,x[-1]+.125,z[0]-.125,z[-1]+.125),origin='lower',interpolation='bilinear',cmap=cc,alpha=.79*(1-np.exp(-abs(y)/(.06 if k<2 else .019))),vmin=low,vmax=high,zorder=2)
            if not ex:a.contour(x,z,v[0],levels=[.5],colors=['#fbfcfa'],linewidths=.92,zorder=4)
            if ex and k<2:
                act=[9,17][j] if k else 0
                track(a,c.xy[0,act],ego,'--',.90)
            actor(a,c,c.e,(-28,3) if j==0 else (-17,16))
            actor(a,c,i,(20,12) if j==0 else (22,-15))
            scale(a,h,4)
    def legend2(x,w,co,lo,hi):
        cb=f.colorbar(mpl.cm.ScalarMappable(cmap=co,norm=Normalize(lo,hi)),cax=f.add_axes([x,.044,w,.019]),orientation='horizontal',ticks=[lo,(lo+hi)/2,hi])
        cb.outline.set_visible(False);cb.ax.tick_params(labelsize=7.5,pad=.8)
    if ex:
        legend2(.06,.52,palette,0,1);legend2(.71,.25,cc,-.2,.2)
    else:
        f.text(.012,.044,'白线　回放接触区边界',ha='left',fontsize=8.3)
        legend2(.32,.27,palette,0,1);legend2(.71,.25,cc,-.2,.2)
    save(f,'change' if ex else 'aligned')
def rolling():
    data=pd.read_csv(m.out/'replan.csv.gz').query('stage=="update" and kind=="merge"')
    samples=[11,60];base=rx.conditions('merge',192,92931).iloc[samples]
    p=rx.S(**{k:q.to_numpy() for k,q in base.items()});state=rx.initial(0.,p,False)
    traj=[];gap=[]
    for key in ('brake','full'):
        d=data[data.policy==key].set_index('case').loc[samples]
        prior=rx.straight(p)
        for k,t in enumerate(rx.revisions):
            paths,valid=rx.plans(prior,t)
            a=d['a'+str(k)].astype(int).to_numpy()
            prior=paths[np.arange(2),a]
        z=rx.response(p,False,(prior[...,:2],prior[...,2]))
        contacts=rx.contacts(z.reshape(-1,4,5)).reshape(2,75,6)
        np.testing.assert_array_equal(contacts.min((1,2))<=0,d.hit.values)
        gap.append(contacts);traj.append(z)
    f,ax=layout(2,3,3.12,.2,.23,gap=.025,space=.058)
    for j,num in enumerate(samples):
        tick=np.flatnonzero(np.minimum(gap[0][j],gap[1][j]).min(1)<=0)[0]
        print('closed',num,tick,gap[j][j,tick].argmin(),[np.round(g[j,tick,:4,:2],2).tolist() for g in traj],flush=True)
        for l,a in enumerate(ax[j]):
            if j==0:header(a,['(a) 切入初态','(b) 仅制动重选','(c) 允许组合重选'][l])
            st=state[j] if l==0 else traj[l-1][j,tick]
            x0=p.merge_x[j]/2 if not l else (traj[0][j,tick,0,0]+traj[1][j,tick,0,0])/2+2
            h=15.2 if not l else 10.2
            a.set(xlim=(x0-h,x0+h),ylim=(-.58*h,.58*h),aspect='equal',xticks=[],yticks=[])
            for sp in a.spines.values():sp.set_visible(False)
            a.set_facecolor('#273c46');a.axhspan(-3.65,5.48,color='#566575')
            for y in [-3.65,5.48]:a.axhline(y,color='#dee4ed',lw=.8)
            a.axhline(1.825,color='#d6dbe2',ls=(0,(6,4)),lw=.7)
            contact=l and gap[l-1][j,tick].min()<=0
            for i,col in [(0,ego),(3,target)]:
                if l:track(a,traj[l-1][j,:tick+1,i,:2],col,'--' if i==3 else '-',1.2,False)
                entity(a,Obj(cls='car',dimensions=(rx.W,1.5,rx.L)),st[i,:2],st[i,4],col,'自车 E' if not i else '切入 C',((-2,-18) if not i else (-5,13)) if not l else ((-10,-18) if not i else (12,18)),coral if contact else white)
            note(a,.04,.914,('工况 '+str(num)) if not l else ('接触' if contact else '分离')+' %.2f s'%((tick+1)/25))
    foot(f,'黄实线　自车已行路径　　　　　　　绿虚线　切入车已行路径')
    save(f,'closed')
if __name__=='__main__':
    focus();focus(True);rolling();plotroad();plotroad(True)
