"""Real, matched camera frames. Directly color the analytic field without a blur or rank transform."""
from illustrations import *
from experiments.solver.exposure import query
from experiments.solver.paired_braking import longitudinal
from experiments.solver.path_contact import quadrature
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap
import csv
# Physical recording numbers. The scenes illustrate named geometries; not independent performance data.
examples=[
 ('inD',12,211,16675,209,(55.,-25.4),20.5,'路口交叉'),
 ('rounD',17,247,8762,245,(85.7,-62.),21.,'环岛跟驰'),
 ('highD',21,430,9695,428,(373.,11.8),23.,'高速并行'),
 ('exiD',20,450,7594,442,(390.,-200.),21.5,'匝道汇入')]
cmx=LinearSegmentedColormap.from_list('exposure',[(0,'#333C9B'),(.08,'#466DF0'),(.18,'#2DA5F0'),(.32,'#21E0E5'),(.47,'#4AE598'),(.65,'#FAE45A'),(.83,'#ff993b'),(1.,'#DE4236')],N=1024)
def colors(f,a,top,b):
    c=f.colorbar(mpl.cm.ScalarMappable(cmap=cmx,norm=Normalize(0,top)),cax=f.add_axes([a,.043,b,.017]),orientation='horizontal',ticks=[0,top/2,top])
    c.outline.set_visible(False);c.ax.tick_params(labelsize=7.5,pad=.8)
def paint(a,x,z,v,hi=1):
    r=np.clip(v/hi,0,1);d=(x[1]-x[0])/2
    a.imshow(r,extent=(x[0]-d,x[-1]+d,z[0]-d,z[-1]+d),origin='lower',interpolation='bilinear',
             alpha=.76*(1-np.exp(-r/.09)),cmap=cmx,vmin=0,vmax=1,aspect='equal',zorder=2)
def mesh(org,h,ds=.25):
    x,z=[np.arange(-h,h+ds*.5,ds)+v for v in org]
    return x,z,np.stack(np.meshgrid(x,z),-1).reshape(-1,2)
@lru_cache(4)
def example(k):
    ds,r,e,t,other,*_=examples[k]
    c=from_case(ds,r,e,t);c.p=other
    return c
def prepare():
    from external_learned import grid,load
    from external_field import drift
    model=load('SafeBaseline');rows=[]
    for k,(ds,r,e,f,i,org,h,name) in enumerate(examples):
        c=example(k)
        os=[c.cur[u] for u in c.ids]
        s,R=inputs([c.obj]*len(os),os,[c.pred[u] for u in c.ids])
        x,z,p=mesh(org,h);g=(p-c.center)@R[0]
        d=drift(c.obj,os,g)
        m=grid(model,c.obj,os,g,c.ds=='highD')
        H,E=query(s[:,:1],g)
        H=1-(1-H[:,0]).prod(0);E=E[:,0].max(0)
        old=quadrature(s[:,:1],g,32)[:,0]
        np.testing.assert_allclose(H,1-(1-old).prod(0),atol=1.e-5)
        ho,eo=query(s[:,:1])
        vals=np.stack([d,m,E,H]).reshape(4,len(z),len(x))
        np.savez_compressed(home/'cache'/f'continuous_{ds}.npz',x=x,z=z,scores=vals)
        rows.append([ds,r,e,f,i,1-(1-ho).prod(),eo.max(),E.max(),d.max(),m.max()])
        print(rows[-1],flush=True)
    pd.DataFrame(rows,columns='ds r e f target hold32 E maxE maxDrift maxGssm'.split()).to_csv(home/'study/continuous_scenes.csv',index=False)
def arrows(a,c,h):
    for i in c.ids+[c.e]:
        st=c.cur[i];u=np.array(st.position)
        v=np.array(st.velocity);speed=np.linalg.norm(v)
        if speed<.75:continue
        d=v/speed
        p=u+d*.52*st.dimensions[2]
        end=p+d*min(h*.45,.72*speed)
        co=ego if i==c.e else (mint if i==c.p else cyan)
        a.add_patch(FancyArrowPatch(p,end,arrowstyle='-|>',mutation_scale=7.3,lw=1.16,color=co,
                         shrinkA=.2,shrinkB=.1,zorder=6,path_effects=[pe.withStroke(linewidth=2,foreground=ink)]))
def plates():
    H=4.9;f,ax=layout(4,4,H,.39,.22,.024,.052)
    for j,(ds,r,e,t,i,org,h,name) in enumerate(examples):
        c=example(j)
        with np.load(home/'cache'/f'continuous_{ds}.npz') as g:
            for k,a in enumerate(ax[j]):
                scene(a,c,org,h)
                if k:
                    top=[0,10,6,1][k]
                    paint(a,g['x'],g['z'],g['scores'][k-1],top)
                    if j==3:colors(f,a.get_position().x0+.013,top,a.get_position().width-.026)
                else:
                    tag(a,.03,.969,f'{ds}  {name}',fs=7.6)
                    arrows(a,c,h);bar(a,h)
                cars(a,c)
                if not j:header(a,['(a)  观测与行驶方向','(b)  DRIFT-PDE','(c)  GSSM','(d)  PAIRF 连续暴露'][k])
    f.text(.121,.047,'黄车为自车，绿车为关注对象',ha='center',va='center',fontsize=7.1)
    save(f,'07_scenes')
def slices(short=False):
    ids=[1] if short else [0,1,3]
    H=2.03 if short else 4.81
    f,ax=layout(len(ids),3,H,.32,.23,.025,.055)
    rows=[]
    for j,k in enumerate(ids):
        c=example(k);target_id=c.p
        ds,r,e,t,i,org,h,name=examples[k]
        s,R=inputs([c.obj],[c.cur[i]],[c.pred[i]])
        # All three views use one fixed observation. No measured future is used to draw the heat.
        speed=np.linalg.norm(c.obj.velocity)
        path=c.center+longitudinal([speed],np.arange(1,76)/25)[0,0,...,None]*R[0,:,0]
        # The two counterfactuals (hold vs 4 m/s²) are shown at the same horizon.
        idx=2
        tt=74
        # One field slice in world space. Cancel the hold displacement in the first axis.
        u=s[:,:1,:,tt:tt+1].copy()
        u[...,0]+=speed*(tt+1)/25
        pose=path[[0,idx],tt]
        center=pose.mean(0)
        half=[13.8,13.,18.5,15.5][k]
        x,z,g=mesh(center,half)
        heat=query(u,(g-c.center)@R[0])[1].reshape(len(z),len(x))
        scores=query(u,(pose-c.center)@R[0])[1].ravel()
        rows.append([ds,r,e,t,i,*(scores.tolist())])
        for m,a in enumerate(ax[j]):
            if not j:header(a,['(a)  当前车位与外推','(b)  保持原速至 3 s','(c)  制动至 3 s'][m])
            if m==0:
                scene(a,c,org,h);cars(a,c);bar(a,h)
                track(a,path[0],ego,'--')
                track(a,c.pred[i][0][c.pred[i][-1][:-1].argmax()],mint)
                tag(a,.026,.96,f'{ds}  {e} 与 {i}',fs=7.6)
                continue
            scene(a,c,center,half);paint(a,x,z,heat)
            color=ego if m==1 else plum
            b=[0,idx][m-1]
            track(a,path[b],color,'--')
            mark(a,c.obj,pose[m-1],np.arctan2(*c.obj.velocity),color)
            o=c.cur[i];pt=c.tr[i][t+75]
            track(a,[c.tr[i][ttt].position for ttt in range(t,t+76)],mint,'-',1.1)
            mark(a,o,pt.position,pt.yaw,target)
            tag(a,.025,.96,'瞬时值 %.3f'%scores[m-1],fs=7.8)
    f.text(.23,.145/H,'后两列共用同一时刻、同一邻车的预测场',fontsize=7.9,ha='center',va='center')
    colors(f,.51,1,.46)
    if not short:pd.DataFrame(rows,columns='ds r e f target at_hold at_brake'.split()).to_csv(home/'study/time_slices.csv',index=False)
    save(f,'09_sensitivity' if short else 'S9_smooth')
def contact_audit(folder=home):
    """Matched origins for cumulative contact, residual, reduction and exposure."""
    from experiments.solver.path_contact import expand
    from experiments.solver.paired_braking import choose
    f,aa=layout(4,4,5.24,.48,.24,.026,.055)
    rows=[]
    for j,(ds,r,e,t,i,org,h,kind) in enumerate(examples):
        c=example(j)
        s,R=inputs([c.obj]*len(c.ids),[c.cur[u] for u in c.ids],[c.pred[u] for u in c.ids])
        with np.load(home/'cache'/f'continuous_{ds}.npz') as g:
            x,z=g['x'],g['z']
            grid=(np.stack(np.meshgrid(x,z),-1).reshape(-1,2)-c.center)@R[0]
            origins=np.vstack([np.zeros((1,2)),grid])
            q=expand(quadrature(s,origins,32)).clip(0,1)
            worst=(1-(1-q).prod(0)).max(0)
            cost=(q-q[:,:,:1]).max((0,1))
            ag=np.where(cost<=.02,worst,np.inf).min(0)
            assert np.all(ag<=worst[0])
            v=choose(q[...,0].transpose(1,2,0))
            np.testing.assert_allclose(ag[0],np.where(v['transfer']<=.02,worst[:,0],np.inf).min(),atol=1e-6)
            original=expand(quadrature(s,origins[:1],256)).clip(0,1)
            w=choose(original[...,0].transpose(1,2,0))
            risk=w['risk'].max(0)
            E=pd.read_csv(home/'study/continuous_scenes.csv').iloc[j].E
            rows.append([ds,r,e,t,worst[0,0],ag[0],worst[0,0]-ag[0],E,risk[0],risk[w['transfer']<=.02].min()])
            R0=worst[0,1:].reshape(len(z),len(x))
            left=ag[1:].reshape(R0.shape)
            np.testing.assert_allclose(R0,g['scores'][3],atol=1.e-5)
            for k,(a,M,val) in enumerate(zip(aa[j],(R0,left,R0-left,g['scores'][2]),rows[-1][4:8])):
                scene(a,c,org,h)
                paint(a,x,z,M)
                cars(a,c)
                tag(a,.027,.962,f'{ds}   {val:.3f}' if k==0 else f'{val:.3f}',fs=7.6)
                if k==0:bar(a,h)
                if j==0:header(a,['(a)  保持接触','(b)  受限最小接触','(c)  可降低的接触分值','(d)  保持时连续暴露'][k])
    f.text(.012,.052,'角标为黄车原位值，各列色标固定',fontsize=8,va='center')
    f.text(.012,.019,'前三列满足 (a) = (b) + (c)，末列衡量接近程度与持续时间。',fontsize=7.6,va='center')
    colors(f,.57,1,.40)
    for ext in ('pdf','png','svg'):f.savefig(folder/'figures'/f'audit_exposure.{ext}',dpi=375)
    plt.close(f)
    d=pd.DataFrame(rows,columns='ds r e f R32 Ag32 delta32 E32 R256 Ag256'.split())
    d.to_csv(folder/'study/exposure_audit.csv',index=False)
    print(d.to_string(index=False))

if __name__=='__main__':
    prepare();plates();slices();slices(True);contact_audit()
