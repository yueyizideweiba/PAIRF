"""Isolate the incremental term on the very same observed state. Shadow advice never touches a command queue."""
from pathlib import Path
import numpy as np,pandas as pd,sys
import traffic10,mutual10,unseen10,reserve10,dense11,choice10,contrast11
N=Path(__file__).parent/'study/nine'
dest=N/'shadow'
def run(f):
    tag,kind,seed,n,policy=f.stem.split('_')
    mod={'primary':traffic10,'mutual':mutual10,'novel':unseen10,'reserve':reserve10,'dense':dense11,'fresh':traffic10,'blind':traffic10}[tag]
    name=dest/f.name
    dest.mkdir(exist_ok=True)
    orig=contrast11 if mod==dense11 else choice10
    solve=orig.select
    shadow=[]
    def both(F,valid,mild,cost,base,edge,prob,variant):
        assert variant=='protect'
        inp=(F,valid,mild,cost,base,edge,prob)
        v=solve(*inp,variant)
        k,r,B,P,_=v
        w=solve(*inp,'mean')
        a=w[0];i=np.arange(len(a))
        np.testing.assert_array_equal(w[1],r)
        assert np.allclose(P[i,r],0) and (P[i,k]<=P[i,a]+1e-12).all()
        shadow.append(np.column_stack([k!=r,a!=r,k!=a,P[i,k],P[i,a],B[i,r]-B[i,k],B[i,r]-B[i,a]]))
        return v
    orig.select=both
    ref=pd.read_csv(f)
    allrows=[]
    try:
        d=mod.sample(kind,int(n),int(seed))
        for lo in range(0,len(d),96):
            b=d.iloc[lo:lo+96]
            shadow.clear()
            tr,c=mod.simulate(kind,b,'protect',save=True)
            z=np.concatenate(shadow)
            assert len(z)==len(c)
            assert np.array_equal(z[:,0]>0,c[:,2]!=c[:,4])
            fram=pd.DataFrame(z,columns=['full','ablate','switch','P_full','P_ablate','B_drop_full','B_drop_ablate'])
            fram.insert(0,'tick',c[:,1].astype(int))
            fram.insert(0,'case',lo+c[:,0].astype(int))
            allrows.append(fram)
            observed=ref.iloc[lo:lo+len(b)]
            for j,record in enumerate(observed.itertuples()):
                idx=np.where(mod.contacts(tr[j]).min(1)<=0)[0]
                assert record.hit==bool(len(idx)) and record.stop==(idx[0] if len(idx) else 125)
    finally:
        orig.select=solve
    ans=pd.concat(allrows,ignore_index=True)
    assert np.array_equal(ans.groupby('case').full.sum(),ref.changed)
    ans.to_csv(name.with_suffix('.csv.gz'),index=False)
    print(kind,len(ans),ans.switch.sum(),ans.groupby('case').switch.max().sum(),flush=True)
def summary():
    stats=[]
    for f in sorted(N.glob('*_*_*_*_protect.csv')):
        tag,k,*_=f.stem.split('_')
        g=tag+'_'+k if k in ('occluded','aware') else tag
        a=pd.read_csv(dest/(f.name+'.gz'))
        dif=a[a['switch']>0]
        stats.append([g,len(a),a.case.nunique(),int(a.full.sum()),int(a.ablate.sum()),len(dif),dif.case.nunique(),int((a.P_ablate>0).sum()),a.P_full.sum(),a.P_ablate.sum(),a.B_drop_full.sum(),a.B_drop_ablate.sum()])
    df=pd.DataFrame(stats,columns='group steps episodes reselect_calls noP_calls changed_calls changed_episodes calls_with_positive_noP_score sum_P sum_P_noP sum_Bdrop sum_Bdrop_noP'.split()).groupby('group').sum()
    df.to_csv(N/'shadow.csv')
    print(df)
if __name__=='__main__':
    if len(sys.argv)==1:summary()
    else:
        for f in sorted(N.glob(sys.argv[1]+'_*_*_*_protect.csv')):run(f)

