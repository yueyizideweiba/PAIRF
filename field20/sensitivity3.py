"""Keep scoring rules and weights fixed. Resolve near-zero probe directions exactly and recompute affected recordings."""
from analysis3 import *
from road_data import root
def evaluate():
    import updated as u
    alt=out/'precision';alt.mkdir(exist_ok=True)
    ori=root
    u.root=alt
    report=[]
    for item in pd.read_csv(out/'probe_precision.csv').itertuples():
        if not item.key.startswith('test') or not item.changes:continue
        _,ds,j=item.key.split('_')
        fname=ds+'_'+j;f=tmp/fname
        a=dict(np.load(ori/(item.key+'.npz')))
        old=a['m']
        p=a['pos'];R=a['R'];frame=raw(ds,int(j))[0]
        v=np.linalg.norm(frame.loc[list(map(tuple,a['ids'])),['xVelocity','yVelocity']].values,axis=-1)
        dist=np.maximum(4,v)[:,None,None]*np.linspace(0,3.5,8)[None,:,None]
        points=np.stack(np.broadcast_arrays(dist,np.array([-16,-12,-9,-6,-4,-2,-1,0,1,2,4,6,9,12,16])[None,None]),-1)
        pts=p[:,None]+points.reshape(len(v),-1,2)@np.where(abs(R)<np.finfo(float).eps,0.,R).transpose(0,2,1)
        a['m']=sh.intersects_xy(surface(ds,int(j)),*np.moveaxis(pts,-1,0)).astype('f')
        assert (a['m']!=old).sum()==item.changes
        np.savez(alt/(item.key+'.npz'),**a)
        rows=u.source(f)[2][1]
        prior=pd.read_csv(out/'actions3.csv.gz').query('ds==@ds and r==@j0',local_dict={'ds':ds,'j0':int(j)}).reset_index(drop=True)
        fresh=pd.concat([evalbatch(rows[k:k+32],256) for k in range(0,len(rows),32)],ignore_index=True)
        for col in ('ds','r','site','road'):fresh[col]=prior[col]
        p0,p1=[choices(x)[1] for x in [prior,fresh]]
        assert np.all(prior.hit==fresh.hit)
        report.append([fname,item.changes,(old!=a['m']).any(1).sum(),(p0.jointpair!=p1.jointpair).sum(),(p0.jointpair_hit!=p1.jointpair_hit).sum(),(p0.grade!=p1.grade).sum(),abs(prior.w-fresh.w).max()])
        fresh.to_csv(alt/(fname+'.csv.gz'),index=False)
    q=pd.DataFrame(report,columns='recording probes targets decisions contacts grades max_delta'.split())
    print(q)
    q.to_csv(out/'sensitivity3.csv',index=False)
if __name__=='__main__':evaluate()
