from symbols import keylines
from graphics import *
from experiments.solver.analytic_contact import _yaw_series,_joint_rect_prob,minkowski_half_extents,mode_contact_probability
def original():
    c=get(X);i=95
    cfg=b.C.load_config()
    pp=next(Path('highD_inD_exiD_rounD/inD-dataset').rglob('15_recordingMeta.csv')).parent
    net=PredictorQTP('runs/models/qtp.pt',horizon_s=3.,dt=.2,max_hist=12)
    ctx=b.LA.build_window('inD',15,c.f,i,history_frames=12,future_frames=75,data_dir=str(pp.resolve()),config=cfg,require_future=False).online_context()
    cal=b.CF.load('runs/models/conformal_qtp.json')
    batch=b.CF.apply_to_batch(net.predict(ctx),cal,group='inD')[0];o=ctx.tracks[i][c.f]
    hs,pu=b.ACS.from_batch(batch,i,o.cls,o.dimensions,.2,15,yaw0=o.yaw)
    a=b.ACS.build_actionset(c.obj,[],b.PARAMS,3.,.2).u0
    u=b.ACS.rollout(b.ACS._pose_of(c.obj),(c.obj.velocity[0],0.,c.obj.velocity[1]),a,3.,.2,b.PARAMS,dims=c.obj.dimensions)
    xy=np.array([[p[0,3],p[2,3]] for p in u['poses']])
    yaw=np.array([np.arctan2(p[0,2],p[2,2]) for p in u['poses']])
    center=np.array([64.,-27.]);h=16.
    x,z,g=mesh(center,h,.25)
    fields=[]
    for mode in hs:
        hxy=np.array(mode.xy);oang=_yaw_series(hxy,o.yaw);cov=mode.provenance['cov_profile']
        bands=[]
        for j,h0 in enumerate(yaw):
            hl,hw=minkowski_half_extents(c.obj.dimensions,o.dimensions,oang[j]-h0)
            v=np.array([np.sin(h0),np.cos(h0)]);bvec=v[::-1]*[1,-1]
            d=hxy[j]-xy[j]-np.vstack([g-c.center,[0.,0.]])
            M=np.eye(2)*mode.sigma_m**2 if cov is None else np.array(cov[j])[[0,1,1,2]].reshape(2,2)
            sl,sw=np.sqrt([max(1e-8,v@M@v),max(1e-8,bvec@M@bvec)])
            one=np.ones(len(d));rho=(v@M@bvec)/(sl*sw)
            bands.append(_joint_rect_prob(hl*one,hw*one,d@v,d@bvec,sl*one,sw*one,rho*one))
        check=mode_contact_probability(u['poses'],c.obj.dimensions,hxy,o.dimensions,.2,mode.sigma_m,cov,other_yaw0=o.yaw)
        np.testing.assert_allclose(np.array(bands)[:,-1],check['p_by_step'],atol=2e-6)
        fields.append(np.array(bands)*mode.prob)
    p=np.sum(fields,axis=0)
    print('single-step',p.max(axis=1),p[:,-1],flush=True)
    fig,ax=layout(1,3,2.65,.4,.22)
    for l,t in enumerate([4,9,14]):
        a=ax[0,l];mapview(a,c,center,h)
        header(a,'(%s) 时距 %.1f s'%('abc'[l],(t+1)/5))
        paint(a,x,z,p[t,:-1].reshape(len(z),len(x)),hi=.2)
        track(a,xy[:t+1],ego,'--')
        for mode in hs:
            if mode.prob>.02:track(a,np.vstack([o.position,mode.xy[:t+1]]),cyan,'-',.58+mode.prob)
        actor(a,c,97,(-25,4));actor(a,c,95,(23,2));scale(a,16,4)
    cb=fig.colorbar(mpl.cm.ScalarMappable(cmap=cmx,norm=Normalize(0,.2)),cax=fig.add_axes([.58,.069,.35,.021]),orientation='horizontal',ticks=[0,.1,.2],extend='max')
    cb.outline.set_visible(False);cb.ax.tick_params(labelsize=7.5,pad=.8);keylines(fig,[('自车保持',ego,'--'),('邻车预测',cyan,'-')],x=.27,y=.18)
    save(fig,'single')
if __name__=='__main__':original()
