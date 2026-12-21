"""A second geometry check at each time, method and vehicle pair for every P switch.
Unlike the simulator log, require BOTH vehicles to exist in BOTH trajectories."""
import os,json,gzip,numpy as np,pandas as pd
from pathlib import Path
B=Path(__file__).resolve().parent
def sat(a,b):
    h=a[:,4];g=b[:,4]
    c=np.abs(np.cos(h-g));s=np.abs(np.sin(h-g))
    dx,dy=(a[:,:2]-b[:,:2]).T
    def sep(p,q,angle):
        along=np.abs(dx*np.cos(angle)+dy*np.sin(angle))
        lat=np.abs(dx*np.sin(angle)-dy*np.cos(angle))
        return np.maximum(along-(p[:,5]+q[:,5]*c+q[:,6]*s)*.5,lat-(p[:,6]+q[:,6]*c+q[:,5]*s)*.5)
    return np.maximum(sep(a,b,h),sep(b,a,g))
def active(t):
    return ((t[:,:,0]>-9000)&(t[:,:,10]==0)&(t[:,:,5]>0)&(t[:,:,6]>0)&(t[:,:,9]==1))
def check(j,bg,v,t):
    x,y=[np.load(B/'traces'/f'{j}_{bg}_{m}.npz') for m in ('matched','without')]
    a,b=[q['trace'][:t+1] for q in (x,y)];ego=int(x['ego']);ca,cb=[json.loads(str(q['commands'])) for q in (x,y)]
    start=next(i for i,z in enumerate(ca) if z and z['matched'][2]!=z['without'][2])
    assert ca[:start+1]==cb[:start+1] and np.array_equal(a[:start+1],b[:start+1])
    good=active(a)&active(b)
    rec=[]
    pairs=set()
    for m,path in [('matched',a),('without',b)]:
        for when,i,k,d in v[m]['close']:
            if when<=t and good[when,i] and good[when,k] and ego not in (i,k):
                pairs.add((i,k))
    for i,k in sorted(pairs):
        use=good[:,i]&good[:,k]&(abs(a[:,i,7]-a[:,k,7])<3)&(abs(b[:,i,7]-b[:,k,7])<3)
        use[0]=False
        frames=np.flatnonzero(use)
        d,f=[sat(path[use,i,:],path[use,k,:]) for path in (a,b)]
        for m,g in zip(('matched','without'),(d,f)):
            logged={when:dist for when,ii,kk,dist in v[m]['close'] if ii==i and kk==k}
            expected=np.array([logged.get(when,1.5) for when in frames])
            np.testing.assert_allclose(g.clip(0,1.5),expected,atol=3e-5,rtol=0)
        score=lambda distance:.5*(1-distance/1.5).clip(0,1)
        dd=score(d)-score(f);dv=dd.sum()*.1
        first=np.flatnonzero(abs(d-f)>1e-5)
        rec.append(dict(j=j,bg=bg,scenario=v['matched']['scenario'],ego_id=int(a[0,ego,8]),first_step=start,
                        candidate=ca[start]['matched'][2],without_candidate=ca[start]['without'][2],
                        i=i,k=k,i_id=int(a[0,i,8]),k_id=int(a[0,k,8]),common_frames=len(frames),
                        first_gap_diff=int(frames[first[0]]) if len(first) else -1,
                        min_gap_m=d.min(),min_gap_without_m=f.min(),min_step=int(frames[d.argmin()]),
                        min_without_step=int(frames[f.argmin()]),delta_integral_s=dv,
                        under_1m_frames=int(sum(d<1)),under_1m_without_frames=int(sum(f<1))))
    return rec
def main():
    raw={j:(bg,v) for j,bg,_,v in map(json.loads,gzip.open(B/'records.jsonl.gz','rt'))}
    rows=[]
    for j,t in pd.read_csv(B/'switches.csv')[['j','common_t']].itertuples(index=False,name=None):
        bg,v=raw[j]
        rows.extend(check(j,bg,v,t))
    df=pd.DataFrame(rows);df.to_csv(B/'verified_gaps.csv',index=False)
    print(df.query('abs(delta_integral_s)>0.00001').round(5).to_string(index=False))
    print('delta_s (both present)',df.delta_integral_s.sum())
if __name__=='__main__':main()
