from plates5 import *
import os
P=m.out/'nine'
tide=LinearSegmentedColormap.from_list('tide',[(0,'#193577'),(.12,'#297ed4'),(.26,'#21cbdb'),(.42,'#78e7ba'),(.63,'#ffe375'),(.81,'#ff9236'),(1.,'#ce282d')])
def atlas(u,c,d,k,t,video=False):
    mapview(u,c,[91.5,-31.25],21.6)
    v=d['heat'][t]
    im=u.imshow(v,origin='lower',extent=d['extent'],cmap=tide,vmin=0,vmax=1,interpolation='bilinear',alpha=.78*(1-np.exp(-v/.095)),zorder=2)
    for i,off in {558:(-21,-6),560:(22,-5),555:(-10,20),557:(17,12),559:(-23,-6),556:(-24,-11)}.items():
        actor(u,c,i,off,co=(ego if i==556 else target if i==557 else plum if i==555 else aux),edge=ego if i==556 else 'white')
    path=np.vstack([c.center,c.xy[0,k]])
    track(u,path[:t+2],ego,lw=1.42)
    scale(u,21.6)
    return im
def heat():
    c=current(T)
    f,ax=layout(1,3,2.49,.37,.24,gap=.022)
    for u,k,t,title in zip(ax[0],[0,0,17],[24,74,74],['(a) 保持　1 s','(b) 保持　3 s','(c) 制动并转向　3 s']):
        d=np.load(P/f'field_556_{k}.npz')
        im=atlas(u,c,d,k,t);header(u,title)
    cb=f.colorbar(im,cax=f.add_axes([.601,.081,.36,.026]),orientation='horizontal',ticks=np.linspace(0,1,6))
    cb.outline.set_visible(False);cb.ax.tick_params(labelsize=7.6,pad=1,length=2)
    f.text(.582,.09,'风险场暴露值',fontsize=8.1,ha='right',va='center')
    keylines(f,[('自车从实测位置出发的路径',ego,'-')],x=.192,y=.225,sz=8.05)
    save(f,'atlas10')
turn=('rounD',21,556,21205)
actions=[0,13,9]
def timeline(c):
    d=np.stack([[gap(c,i,k,0) for i in c.ids] for k in actions])
    stops=[int(np.where(t.min(0)<=0)[0][0]) if t.min()<=0 else 74 for t in d]
    assert stops==[36,74,74] and (d[:,:,:].min(2)<=0).sum()==2 and c.sel==9
    assert c.tab.road[actions].all()
    return d,stops
def replay(u,c,j,t,video=False):
    k=actions[j];r=23.6
    mapview(u,c,[91.5,-35.5],r)
    offsets=[{555:(-19,21),557:(14,17),556:(-26,-11),559:(-16,-11)},{555:(-6,-20),556:(-25,-6),557:(19,13),559:(-19,-12)},{555:(-6,-20),556:(-26,-7),557:(17,14),559:(17,-12)}][j]
    for i in [555,557,559,556]:
        v=c.cur[i];q,ang=(c.xy[0,k],c.yaw[0,k]) if i==556 else (c.gt[i][:,:2],c.gt[i][:,2])
        line=np.vstack([v.position,q[:t+1]])
        if i!=559:track(u,line,ego if i==556 else cyan if i==557 else WHT,['-','--',':'][[556,557,555].index(i)],1.36,False)
        pos=line[-1]
        if pos[0]>u.get_xlim()[1]+1:continue
        edge='#ff724b' if (j==0 and i in [555,556] and t==36) or (j==1 and i in [556,557] and t==74) else WHT
        actor(u,c,i,offsets[i],co=(ego if i==556 else target if i==557 else plum if i==555 else aux),edge=edge,pos=pos,yaw=ang[t] if t>=0 else v.yaw)
    scale(u,r)
def transfer():
    c=current(turn);d,stops=timeline(c)
    f,ax=layout(1,3,2.32,.29,.24,gap=.022)
    for j,u in enumerate(ax[0]):
        replay(u,c,j,stops[j])
        header(u,['(a) 保持　1.48 s','(b) 制动与大幅转向　3 s','(c) 制动与小幅转向　3 s'][j])
        note(u,.95,.90,['接触 555','接触 557','全程分离'][j],WHT,8.3,'right')
    keylines(f,[('自车 556',ego,'-'),('实测 555',WHT,':'),('实测 557',cyan,'--')],y=.133)
    save(f,'transfer10')
if __name__=='__main__':heat();transfer()
