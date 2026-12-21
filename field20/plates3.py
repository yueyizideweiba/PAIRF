from redraw import *
from opposing import gap
def paired():
    c=current(D);i=65
    s,M=inputs([c.obj],[c.cur[i]],[c.pred[i]])
    s=s[0,[0,6]].astype(float)
    u,v=draws(256).T
    x=s[...,0,None]+u*s[...,2,None]+v*s[...,3,None]
    y=s[...,1,None]+u*s[...,15,None]+v*s[...,6,None]
    gaps=np.maximum.reduce([abs(x)-s[...,7,None],abs(y)-s[...,8,None],abs(x*s[...,5,None]+y*s[...,4,None])-s[...,9,None],abs(x*s[...,4,None]-y*s[...,5,None])-s[...,10,None]])
    hit=gaps.min(2)<=0
    f,ax=layout(1,4,1.97,.21,.23)
    for j in (0,1):
        valid=hit[j]&~hit[1-j]
        weight=(valid*s[0,:,0,11,None]).sum()/256
        k=np.argmax(s[0,:,0,11]*valid.sum(1))
        js=np.where(valid[k])[0];margin=gaps[1-j,k].min(0)[js]
        n=js[np.argmin(abs(margin-np.median(margin)))]
        t=np.flatnonzero(gaps[j,k,:,n]<=0)[0]
        paths=c.xy[1,[0,3]]
        p=np.c_[x[0,k,:,n],y[0,k,:,n]]@M[0].T+paths[0]
        h=c.yaw[1,0,t]+np.arctan2(s[0,k,t,4],s[0,k,t,5])
        print('paired',j,k,n,t,weight,flush=True)
        for b in (0,1):
            a=ax[0,2*j+b];pt=paths[b,t]
            mapview(a,c,(paths[:,t].mean(0)+p[t])*.5,9.25)
            track(a,paths[b,:t+1],ego);track(a,p[:t+1],cyan)
            edge=coral if b==j else white
            sign=1 if pt[1]>=p[t,1] else -1
            actor(a,c,66,(0,sign*22),edge=edge,pos=pt,yaw=c.yaw[1,b*3,t]);actor(a,c,i,(0,-sign*22),edge=edge,pos=p[t],yaw=h)
            note(a,.04,.925,'%.2f s  '%((t+1)/25)+('接触' if j==b else '分离'))
            header(a,['(a) 甲　保持','(b) 甲　制动','(c) 乙　保持','(d) 乙　制动'][2*j+b])
    foot(f,'样本甲　消除接触                                      样本乙　新增接触')
    save(f,'joint3')
def contrast():
    f,ax=layout(2,3,4.24,.05,.21,gap=.028,space=.04)
    for row,(frame,k,m0,i) in enumerate([(21187,0,1,555),(21269,17,16,557)]):
        c=current(('rounD',21,556,frame))
        gt=c.gt[i];obj=c.cur[i]
        assert m0==c.sel
        G=np.array([gap(c,i,a,1) for a in (k,m0)])
        t=np.flatnonzero(G[0]<=0)[0];assert G[1].min()>0
        print('outcome',frame,k,m0,(t+1)/25,G[:,t],G[1].min())
        for j,a in enumerate(ax[row]):
            if not row:header(a,['(a) 同一初始观测','(b) 备选动作','(c) 实际选中动作'][j])
            u=k if j==1 else m0
            path=c.xy[1,u];pos=path[t] if j else c.center;p=gt[t,:2] if j else obj.position
            center=(c.xy[1,[k,m0],t].mean(0)+p)/2 if j else (np.array(p)+pos)/2
            radius= [19.5,9.3][row]
            if not row and j:center+=np.array([2.,.5])
            mapview(a,c,center,radius)
            if j:
                track(a,path[:t+1],ego);track(a,gt[:t+1,:2],cyan)
            edge=coral if j==1 else WHT
            if not row:
                loc=c.gt[557][t] if j else np.array([*c.cur[557].position,c.cur[557].yaw])
                actor(a,c,557,(12,11),co=target,pos=loc[:2],yaw=loc[2])
            actor(a,c,c.e,(-20,-8) if not row else (-15,21 if pos[1]>p[1] else -21),edge=edge,pos=pos,yaw=c.yaw[1,u,t] if j else c.obj.yaw)
            actor(a,c,i,(22,12) if not row else (15,-21 if pos[1]>p[1] else 21),co=aux if not row else target,edge=edge,pos=p,yaw=gt[t,2] if j else obj.yaw)
            label=('帧 '+str(frame)+'　0 s') if not j else ([['保持','制动'],['组合','转向']][row][j-1]+'　%.2f s　'%((t+1)/25)+('接触' if j==1 else '分离'))
            note(a,.035,.933,label)
            scale(a,radius,5 if not row else 3)
    save(f,'contrast3')
def compare():
    f,ax=layout(2,3,4.45,.40,.22,gap=.03,space=.05)
    pal=LinearSegmentedColormap.from_list('p',['#1570bd','#00c0cb','#ffe165','#f77133'])
    for j,key in enumerate([X,T]):
        c=current(key)
        d=np.load(m.out/('compare'+str(c.e)+'.npz'))
        x,y=d['x'],d['z'];truth,peak,acc=d['score']
        for h,a in enumerate(ax[j]):
            if j==0:header(a,['(a) 实测未来的接触区域','(b) TUM 重叠峰值','(c) 首次接触累计'][h])
            mapview(a,c,c.center,14)
            if not h:a.contourf(x,y,truth,levels=[.5,1.5],colors=['#30cbe0'],alpha=.5,zorder=3)
            else:
                layer=[peak,acc][h-1]
                error=(layer>.5).astype(int)-truth
                a.contourf(x,y,error,levels=[-1.5,-.5,.5,1.5],colors=['#1bcbe7dd','#00000000','#ff9843dd'],zorder=2)
                note(a,.04,.93,'多报 %d　漏报 %d'%(((layer>.5)&(truth==0)).sum(),((layer<=.5)&(truth==1)).sum()))
            a.contour(x,y,truth,levels=[.5],colors=[white],linewidths=.68,zorder=4)
            if h==0:note(a,.04,.93,'%s  第 %d 帧'%(c.ds,c.f))
            for i in c.cur:
                p=c.cur[i].position
                if np.max(abs(p-c.center))>13.6 or i==559:continue
                if i==c.e:off=(-24,-10) if not j else (-23,10)
                else:off={6:(-13,-18),3:(16,5),89:(-15,13),555:(23,-13),95:(22,6),557:(19,-12)}.get(i,(13,12))
                actor(a,c,i,off,txt="行人89" if i==89 else None,co=ego if i==c.e else (target if i in (95,557) else aux))
            scale(a,14,4)
    from matplotlib.patches import Patch
    f.legend(handles=[Patch(fc=col,ec=ink,lw=.6,label=title) for col,title in [('#30cbe0','（a）回放接触区'),('#1bcbe7','（b）（c）漏报'),('#ff9843','（b）（c）多报')]],loc='center',bbox_to_anchor=(.38,.039),ncol=3,fontsize=8.0,borderpad=0)
    keylines(f,[('回放边界',white,'-')],x=.87,y=.175)
    save(f,'compare3')
def make():
    ov.get=current
    ov.overview();ov.tier();paired();contrast();compare()
    roads();changes(False)
if __name__=='__main__':make()
