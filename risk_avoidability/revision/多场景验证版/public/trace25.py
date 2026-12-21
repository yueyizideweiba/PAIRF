"""Re-run each P-changing case from the beginning. Compare actual first-step motion
and trajectories, stopping at the shorter valid common rollout. No policy feedback."""
import json,os,sys
from pathlib import Path
import numpy as np, pandas as pd
from summary25 import first as first_difference, here as D, home as out
def clean_padding(path):
    # GPUDrive's invalid padded entries have x=y=-10000. Heading and removed
    # are uninitialized for those slots. Preserve every physical entity exactly.
    with np.load(path) as f: data={k:f[k] for k in f.files}
    a=data['trace'];missing=a[:,:,0]==-10000
    assert (a[:,:,1][missing]==-10000).all()
    a[:,:,4][missing]=0.
    a[:,:,10][missing]=1
    with path.with_suffix('.partial').open('wb') as f: np.savez_compressed(f,**data)
    path.with_suffix('.partial').replace(path)
def export(j,bg):
    import local25 as q
    d=D/'traces';d.mkdir(exist_ok=True)
    os.environ['TRACE17']=str(d)
    path=out/'results'/f'{j}_pair_{bg}.json'
    exp=json.loads(path.read_text())
    for m in ('matched','without'):
        if (d/f'{j}_{bg}_{m}.npz').exists():continue
        a=q.trial(j,m,bg)
        for key in ('steps','events','hit','road','goal','used','decisions','close'):
            assert a[key]==exp[m][key],(j,bg,m,key)
    for m in ('matched','without'):clean_padding(d/f'{j}_{bg}_{m}.npz')
    print(j,bg,'trace verified',flush=True)
def compare(j,bg):
    x,y=[np.load(D/'traces'/f'{j}_{bg}_{m}.npz') for m in ('matched','without')]
    k=int(x['ego']);assert int(y['ego'])==k and np.array_equal(x['off'],y['off'])
    ca,cb=[json.loads(str(q['commands'])) for q in (x,y)]
    t=next(i for i,z in enumerate(ca) if z and z['matched'][2]!=z['without'][2])
    assert ca[:t+1]==cb[:t+1]
    a,b=x['trace'],y['trace']
    np.testing.assert_array_equal(a[:t+1],b[:t+1])
    end=min(len(a),len(b));a=a[:end];b=b[:end]
    good=(a[:,:,10]==0)&(b[:,:,10]==0)&(a[:,:,0]>-9000)&(b[:,:,0]>-9000)&(a[:,:,5]>0)&(a[:,:,6]>0)&(a[:,:,9]==1)
    npc=good.copy();npc[:,k]=False
    delta=np.linalg.norm(a[:,:,:2]-b[:,:,:2],axis=-1)
    first=np.where(good[:,k]&(delta[:,k]>1e-5))[0]
    return dict(j=j,bg=bg,first_P_frame=t,first_changed_pose=int(first[0]) if len(first) else -1,
           movement_next_m=delta[t+1,k] if good[t+1,k] else np.nan,valid_ego_frames=int(good[:,k].sum()),
           max_ego_shift_m=delta[good[:,k],k].max(initial=0.),max_npc_shift_m=delta[npc].max(initial=0.),
           candidate=int(ca[t]['matched'][2]),without_candidate=int(ca[t]['without'][2]))
def main():
    replay='--replay' in sys.argv
    if not replay:
        from fast5 import setup
        setup()
        import audit9
        sys.modules['pairs5']=audit9
    cases=list(pd.read_csv(D/'switches.csv')[['j','bg']].itertuples(index=False,name=None))
    if not replay:
        slot=int(sys.argv[1]);workers=int(sys.argv[2])
        for j,bg in cases[slot::workers]:
            export(j,bg)
            print(compare(j,bg), flush=True)
        return
    df=pd.DataFrame([compare(j,bg) for j,bg in cases])
    print(df.to_string(index=False))
    if len(df):df.to_csv(D/'motion.csv',index=False)
if __name__=='__main__':main()
