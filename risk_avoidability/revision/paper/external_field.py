"""Unmodified DRIFT PDE solver at a pinned commit. Calibrated for neither AP nor test locations."""
from types import SimpleNamespace,ModuleType
import importlib.util,sys
from fetch_external import root,digest
from unseen import work,out
from paired_study import tmp,here,inputs
from benchmark import replay_grid,measure,overlap
from scipy.ndimage import map_coordinates
import numpy as np
import pandas as pd
import pickle

def engine():
    path=root/'pde_solver.py'
    assert digest(path)=='26ce06bedeb9e8ee3942ef16985a6cb4242570d21628778f9efc1c805445b0e4'
    # Repo requires a local "config" module. Source & diffusion constants from Table I.
    cfg=SimpleNamespace(sigma_x=12.,sigma_y=3.,D0=1.,D_occ=3.,lambda_decay=.15,lambda_shadow=1.3,
        lambda_geo=1.,tau=.08,L_decay=50.,merge_x_start=1e6,merge_x_end=1e6+100,post_smooth_sigma=0)
    old=sys.modules.get('config')
    sys.modules['config']=ModuleType('config')
    sys.modules['config'].Config=cfg
    try:
        spec=importlib.util.spec_from_file_location('drift_pinned',path)
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if old is None:del sys.modules['config']
        else:sys.modules['config']=old
    return mod,cfg

dr,cfg=engine()

def basis(s):
    v=np.linalg.norm(s.velocity)
    a=np.array(s.velocity)/v if v>1e-6 else np.array([np.sin(s.yaw),np.cos(s.yaw)])
    return np.array([a,[a[1],-a[0]]]).T

def drift(e,others,g,dx=2.):
    """World-fixed grid aligned to initial forward axis; sample peak along translated hold paths."""
    R=basis(e)
    actors=[]
    for i,s in enumerate([e]+list(others)):
        p=np.subtract(s.position,e.position)@R
        v=np.array(s.velocity)@R
        h=np.array([np.sin(s.yaw),np.cos(s.yaw)])@R
        w,_,l=s.dimensions
        actors.append(dict(id=i,x=p[0],y=p[1],vx=v[0],vy=v[1],heading=np.arctan2(h[1],h[0]),
                           width=w,length=l,**{'class':'truck' if l>7.5 or s.cls in ('bus','truck','trailer') else 'car'}))
    speed=actors[0]['vx']
    cfg.dx=cfg.dy=dx
    bound=np.max(abs(g),axis=0)+18
    xs=np.arange(-np.ceil(bound[0]/dx),np.ceil((bound[0]+3*speed)/dx)+1)*dx
    ys=np.arange(-np.ceil(bound[1]/dx),np.ceil(bound[1]/dx)+1)*dx
    X,Y=cfg.X,cfg.Y=np.meshgrid(xs,ys)
    solver=dr.PDESolver(enable_activity_decay=False)
    count=max(75,int(np.ceil(3*max(abs(a['vx'])+abs(a['vy']) for a in actors)/(.8*dx))))
    dt=3/count
    best=np.zeros(len(g))
    for j in range(count):
        for s in actors:
            s['x']+=dt*s['vx'];s['y']+=dt*s['vy']
        cars=actors[1:]
        ego=actors[0]
        q=dr.compute_Q_vehicle(cars,ego,X,Y)
        occ,mask=dr.compute_Q_occlusion(cars,ego,X,Y)
        vx,vy,*_=dr.compute_velocity_field(cars,ego,X,Y)
        D=dr.compute_diffusion_field(mask,X,Y)
        field=solver.step(q+occ,D,vx,vy,dt=dt,shadow_mask=mask if mask.any() else None)
        vals=map_coordinates(field,[(g[:,1]-ys[0])/dx,(g[:,0]+ego['x']-xs[0])/dx],order=1)
        best=np.maximum(best,vals)
    assert np.isfinite(best).all()
    return best

def groups():
    g=np.stack(np.meshgrid(np.arange(-30,31),np.arange(-12,13)),-1).reshape(-1,2)
    for (ds,rid),df in pd.read_csv(out/'spatial.csv').groupby(['ds','r']):
        _,_,rows=pickle.loads((tmp/f'{ds}_{rid}').read_bytes())
        cases={(e,r['frame']):p for e,r,p in rows}
        for z in df.itertuples():
            parts=cases[z.e,z.f]
            es,os,pr,gt,_=zip(*parts)
            e=es[0];R=basis(e)
            c=SimpleNamespace(obj=e,center=np.array(e.position),cur=dict(enumerate(os)),ids=range(len(os)))
            valid=~overlap(c,R,g)
            truth=replay_grid(parts,R,g[valid])
            assert len(truth)==z.free and truth.sum()==z.positives
            yield z,e,os,g[valid],truth

def example(name,step=4):
    from art import data
    c=data(name)
    # Same world-space one-metre probes for all displayed scores.
    x,y=c.field['x'][::step],c.field['z'][::step]
    g=(np.stack(np.meshgrid(x,y),-1).reshape(-1,2)-c.center)@basis(c.obj)
    return c,x,y,g

def main():
    rows=[]
    for z,e,os,g,y in groups():
        q=drift(e,os,g)
        ap,rc=measure(y,q) if y.any() else (np.nan,np.nan)
        rows.append((z.ds,z.r,z.e,z.f,ap,rc,q.max()))
        if len(rows)%10==0:print(len(rows),flush=True)
    pd.DataFrame(rows,columns='ds r e f drift_ap drift_recall max_value'.split()).to_csv(out/'drift.csv',index=False)
    for name in ('inD','rounD','highD','exiD'):
        c,x,y,g=example(name)
        q=drift(c.obj,[c.cur[i] for i in c.ids],g)
        np.save(here/'cache'/('drift_'+name+'.npy'),q.reshape(len(y),len(x)))

if __name__=='__main__':main()
