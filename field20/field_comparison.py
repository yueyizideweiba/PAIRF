"""Natural scenes for the analytic model and matched spatial baselines."""
from diagrams import *
from gate_check import PredictorQTP,b
def forecast():
    net=PredictorQTP('runs/models/qtp.pt',horizon_s=3.,dt=.2,max_hist=12)
    cal=b.CF.load('runs/models/conformal_qtp.json')
    f,ax=layout(1,3,1.98,.04,.235)
    for j,k in enumerate([0,1,3]):
        c=example(k);ds,r,e,t,i,org,h,name=examples[k]
        directory=str(next(Path('highD_inD_exiD_rounD/'+ds+'-dataset').rglob('%02d_recordingMeta.csv'%r)).parent.resolve())
        ctx=b.LA.build_window(ds,r,t,i,history_frames=12,future_frames=75,data_dir=directory,config=b.C.load_config(),require_future=False).online_context()
        batch=b.CF.apply_to_batch(net.predict(ctx),cal,group=ds)[0]
        print(ds,t,i,len(batch.modes))
        assert len(batch.modes)==6
        st=c.cur[i];gt=np.stack([o.position for o in c.tr[i].values()])
        pts=np.vstack([gt,*[u.xy for u in batch.modes]])
        mid=(pts.min(0)+pts.max(0))/2
        h=max(10.,np.max(np.ptp(pts,axis=0)*[.53,.71])+3.5)
        a=ax[0,j];scene(a,c,mid,h);header(a,'(%s) %s　%s 号车'%('abc'[j],ds,i))
        for u in sorted(batch.modes,key=lambda y:y.prob):
            track(a,np.vstack([st.position,u.xy]),cyan,'-',.55+1.2*u.prob)
        best=max(batch.modes,key=lambda y:y.prob)
        track(a,np.vstack([st.position,best.xy]),ego,'-',1.2)
        track(a,gt,mint,'--',1.05)
        mark(a,st,st.position,st.yaw,target)
        bar(a,h,5)
    save(f,'six')
def spatial():
    f,ax=layout(2,4,2.83,.353,.215,.028,.055)
    for j in range(2):
        c=example(j);ds,r,e,t,i,org,h,name=examples[j]
        with np.load(home/'cache'/f'continuous_{ds}.npz') as g:
            for col,a in enumerate(ax[j]):
                scene(a,c,org,h)
                if col>0:
                    top=[0,10,6,1][col]
                    paint(a,g['x'],g['z'],g['scores'][col-1],top)
                    if j==1:colors(f,a.get_position().x0+.012,top,a.get_position().width-.024)
                else:arrows(a,c,h);bar(a,h)
                cars(a,c)
                if j==0:header(a,['(a) 观测','(b) DRIFT-PDE','(c) GSSM','(d) 保持暴露'][col])
    f.text(.12,.051,'各列独立色标',ha='center',va='center',fontsize=7.4)
    save(f,'spatial')
if __name__=='__main__':
    forecast();spatial()
