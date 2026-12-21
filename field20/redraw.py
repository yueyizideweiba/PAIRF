"""Generate the main manuscript from v3 forecasts with original observation metadata."""
from plates import *
from examples3 import lookup,evalbatch,policy,infer,root
from symbols import keylines
from experiments.solver.exposure import query
from copy import copy
import overview as ov, plates as pt
@lru_cache(12)
def current(key):
    c=copy(get(key));sets,_=lookup(key)
    c.parts=sets[1][0][2]
    c.raw={o.track_id:z for e,o,z,g,k in sets[0][0][2]}
    c.pred={o.track_id:z for e,o,z,g,k in c.parts}
    c.data,c.margin=m.transformed(c.parts,c.pose,np.zeros(len(c.parts),int))
    c.margin=c.margin.reshape(-1,2,20)
    c.tab=c.tab.copy();d=evalbatch(sets[1],256)
    for k in ['hit','new']:np.testing.assert_array_equal(c.tab[k],d[k])
    z=np.stack([d[x].to_numpy()[None] for x in ['w','h','wp','hp']])
    c.tab['w']=(z[0]+z[2])[0]/2;c.tab['h']=(z[1]+z[3])[0]/2
    c.ref=policy(z,c.tab.road.values[None],'nopair')[0]
    c.sel=policy(z,c.tab.road.values[None],'pair')[0]
    c.status=m.classify(z[[0,2]].mean(0),c.tab.road.values[None])[2][0]
    fil=m.out/('view_'+'_'.join(map(str,key))+'.csv')
    pd.read_csv(fil.with_name('legacy_'+fil.name)).assign(phase=c.status,selection=c.sel).to_csv(fil,index=False)
    return c
def roads():
    fig,ax=layout(2,3,4.10,.265,.22,gap=.028,space=.055)
    for j,(key,i) in enumerate([(('inD',15,97,6784),95),(('rounD',17,615,22661),614)]):
        c=current(key)
        a=dict(np.load(root/f'test_{key[0]}_{key[1]}.npz'))
        ix=np.flatnonzero((a['ids']==[i,c.f]).all(1))[0]
        g,_,p=infer({k:v[ix:ix+1] for k,v in a.items()},'blind')
        xy,_,q=c.raw[i];o=c.cur[i];gt=c.gt[i][:,:2]
        obs=np.array(o.position)
        m1=g[0,p[0,:8].argmax()];m2=xy[q[:8].argmax()]
        pts=np.vstack([obs,m1,m2,gt]);center=(pts.max(0)+pts.min(0))/2
        h=max(10.5,np.max(np.ptp(pts,axis=0)*[.58,.79])+2.8)
        err=np.linalg.norm(np.stack([m1,m2])-gt[4::5],axis=-1).mean(1)
        print('road',key,err)
        for k,u in enumerate(ax[j]):
            if not j:header(u,['(a) 无道路输入','(b) 道路条件预测','(c) 首选轨迹与实测'][k])
            mapview(u,c,center,h);lanes(u,c,'#fff3cc')
            if k<2:
                for v in (g[0] if k==0 else xy):
                    track(u,np.vstack([obs,v]),'#d4e4f2','-',.50,False)
            for v,col,style in [(m1,coral,'--'),(m2,cyan,'-'),(gt,mint,':')] if k==2 else [(m1,coral,'--') if k==0 else (m2,cyan,'-')]:
                track(u,np.vstack([obs,v]),col,style,1.37)
            if k<2:note(u,.035,.925,'首选误差 %.2f m'%err[k])
            else:note(u,.035,.925,'%s　%d 帧'%(c.ds,c.f))
            actor(u,c,i,((-22,14) if not j else (0,-21)),'目标'+str(i),ego)
            scale(u,h,4)
    keylines(fig,[('道路边界','#fff3cc','-'),('候选轨迹','#d4e4f2','-'),('无道路输入',coral,'--'),('道路条件',cyan,'-'),('实测未来',mint,':')])
    save(fig,'road3')
def newfield(c,i,k,org,h):
    x,z,g=mesh(org,h,.25)
    samp=c.data[c.ids.index(i):c.ids.index(i)+1,[0,k]]
    angle=c.yaw[0,[0,k]]
    A=np.stack([np.sin(angle),np.cos(angle)],-1)
    vals=[]
    for j in range(0,len(g),132):
        off=g[j:j+132]-c.center
        s=np.broadcast_to(samp,(len(off),*samp.shape[1:])).copy()
        s[...,0]-=(off@A.transpose(0,2,1)).transpose(1,0,2)[:,:,None,:]
        s[...,1]-=(off@(A[...,::-1]*[1,-1]).transpose(0,2,1)).transpose(1,0,2)[:,:,None,:]
        _,ex=query(s,n=256)
        vals.append(ex[...,0])
    a=np.concatenate(vals).T.reshape(2,len(z),len(x))
    np.savez_compressed(m.out/f'layer{i}.npz',x=x,z=z,ex=a)
    print(i,'exposure',query(samp,n=256)[1].ravel(),a.max(),(a[1]-a[0]).min(),(a[1]-a[0]).max())
def changes(calculate=False):
    f,ax=layout(2,3,4.6,.42,.22,gap=.028,space=.055)
    palette=LinearSegmentedColormap.from_list('exposure',['#322d77','#2f61bf','#36b0dc','#4bd6b3','#dce977','#ffba61'])
    diff=LinearSegmentedColormap.from_list('diff',['#168ee9','#66dcf1','#d9e1df','#ffb74b','#fa6e2f'])
    for j,(key,i,origin,h,k) in enumerate([(X,95,[64,-26],16,9),(T,557,[94,-34],14,17)]):
        c=current(key)
        if calculate:newfield(c,i,k,np.array(origin),h)
        d=np.load(m.out/f'layer{i}.npz');x,z,a=d['x'],d['z'],d['ex']
        for l,u in enumerate(ax[j]):
            if not j:header(u,['(a) 保持运动','(b) 制动并偏转','(c) 风险场暴露值之差'][l])
            mapview(u,c,origin,h)
            y=a[l] if l<2 else a[1]-a[0]
            mm=1 if l<2 else .2
            u.imshow(y,extent=(x[0]-.125,x[-1]+.125,z[0]-.125,z[-1]+.125),origin='lower',interpolation='bilinear',cmap=palette if l<2 else diff,alpha=.76*(1-np.exp(-abs(y)/(.053 if l<2 else .025))),vmin=0 if l<2 else -mm,vmax=mm,zorder=2)
            if l<2:track(u,c.xy[0,0 if not l else k],ego,'--',1)
            actor(u,c,c.e,(-28,3) if not j else (-17,16))
            actor(u,c,i,(20,12) if not j else (22,-15))
            scale(u,h,4)
    for left,sz,lo,hi,cm0 in [(.29,.312,0,1,palette),(.703,.26,-.2,.2,diff)]:
        cb=f.colorbar(mpl.cm.ScalarMappable(cmap=cm0,norm=Normalize(lo,hi)),cax=f.add_axes([left,.048,sz,.020]),orientation='horizontal',ticks=[lo,(lo+hi)/2,hi],extend='neither')
        cb.outline.set_visible(False);cb.ax.tick_params(labelsize=7.5,pad=.8)
    keylines(f,[('自车路径',ego,'--')],x=.125,y=.21)
    save(f,'exposure3')
if __name__=='__main__':
    roads();changes(True)
