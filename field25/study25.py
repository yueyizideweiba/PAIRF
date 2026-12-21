"""Matched first-event study. The simulator generates history before the first decision.
All policy calls receive observations and ego proposals only."""
from transfer21 import *
from experiments.solver.pairf_reselection import reselect
import time
import confidence23 as prev
a.world=prev.orig_world
root25=Path(__file__).resolve().parent
output=root25/'results'
output.mkdir(exist_ok=True)
BASE=['restart','resume','aware','cross','reveal','watch','courtesy','queue','commit','cautious']
SHIFT=['distance','stagger','recheck','both']
NEW=['softlead','softwatch','softqueue','softwait']
suites={'dev':[(k,222937+73*j,384,True) for j,k in enumerate(BASE+SHIFT+NEW)],
 'prior':[(k,8932459+683*j,1152,False) for j,k in enumerate(SHIFT)],
 'mix':[(k,5190161+71*j,768,False) for j,k in enumerate(SHIFT+BASE)],
 'warm':[(k,5025547+419*j,1152,True) for j,k in enumerate(BASE+SHIFT+NEW)],
 'new':[(k,6854219+121*j,768,True) for j,k in enumerate(BASE+SHIFT+NEW)]}
# Additional stress arms have continuous target influence and a different car-following law.
def other_law(v,lead,g,want):
    return np.clip(.42*(lead-v)+.35*(g-7-1.15*v),-5,np.minimum(2.,np.maximum(0.,(want-v)*2)))
def sim_law(mode,p,r,e,f):
    if mode=='idm':return trial17.idm(r[:,2],e[:,2],np.maximum(1,e[:,0]-r[:,0]),p.speed+p.db)
    if mode=='distance':
        tau=.65+.55*p.margin
        target=np.sqrt((tau*p.limit)**2+np.maximum(0,e[:,2]**2+2*p.limit*(e[:,0]-r[:,0]-6.6)))-tau*p.limit
        return np.clip((np.minimum(p.speed+p.db,target)-r[:,2])/.65,-p.limit,2.2)
    def law(z):return other_law(r[:,2],z[:,2],z[:,0]-r[:,0],p.speed+p.db)
    wt=np.clip((2.65-abs(e[:,1]))/1.60,0.,1.)*(e[:,0]>r[:,0])
    return wt*law(e)+(1-wt)*law(f)
def warmup(p,mode):
    # Initialize the approach 1.6 seconds earlier and continue the same delay queue at zero.
    # Baseline E and F velocities remain constant until the episode begins.
    st=trial17.initial(-1.60,p,True)
    n=len(st); lag=np.rint(p.lag/.04).astype(int)
    past=[]; inputs=[];ids=np.arange(n)
    for j in range(40):
        past.append(st.copy())
        r=st[:,2]
        inputs.append(sim_law(mode,p,r,st[:,0],st[:,1]))
        accel=np.where(j>=lag,np.stack(inputs)[np.maximum(0,j-lag),ids],0.)
        v=np.maximum(0,r[:,2]+.04*accel)
        r[:,0]+=.02*(v+r[:,2]);r[:,2]=v
        st[:,[0,1,3],:2]+=.04*st[:,[0,1,3],2:4]
    # Analytically computed E/F/C avoid boundaries depending on roundoff.
    st[:,[0,1,3]]=trial17.initial(0,p,True)[:,[0,1,3]]
    past.append(st.copy())
    traj=np.stack(past,1)
    assert (trial17.contacts(traj.reshape(-1,4,5))>0).all()
    return st,past,np.stack(inputs)

def environment(kind,warm):
    if kind in SHIFT: mod=simulator();law='distance'
    elif kind in NEW or kind in unseen21.scenes:mod=unseen21.environment();law='smooth' if kind in NEW else 'idm'
    else:mod=unseen17 if kind=='aware' else trial17;law='idm'
    k=dict(zip(NEW,['reveal','watch','queue','commit'])).get(kind,kind)
    src=getattr(mod,'code',Path(trial17.__file__).read_text())
    src=src[src.index('def simulate('):src.index('def sample(')]
    def edit(before,after):
        nonlocal src
        assert src.count(before)==1,before
        src=src.replace(before,after)
    edit('np.arange(20)<4','np.arange(28)<4')
    edit('B[k,None]','braking25[k,None]')
    edit('poses=paths(','poses=augmented(')
    if law=='smooth':
        edit('react[j,:,0]=idm(v[:,2],v[idx,lead],np.maximum(1.,x[idx,lead]-x[:,2]),p.speed+p.db)',"react[j,:,0]=sim_law('smooth',p,st[:,2],st[:,0],st[:,1])")
    if warm:
        edit('history=[initial(-j*dt,p,cross) for j in range(19,-1,-1)]',"st,history,queue0=warmup(p,law)")
        edit('        a+=np.clip',"""        pending=j<lag
        aa[pending,0]=queue0[40+j-lag[pending],idx[pending]]
        a+=np.clip""")
        edit('np.stack(history[19:],1)[live]', 'np.stack(history,1)[live]')
        edit('trace=np.stack(history[19:],1)','trace=np.stack(history[40:],1)')
    env=dict(vars(mod),braking25=cmd,augmented=a.augmented,sim_law=sim_law,warmup=warmup,law=law)
    exec(compile(src,'audit25','exec'),env)
    return mod,k,env

def policy(F,e,h,w,valid,reliable,mode):
    if mode=='ref':m='ego'
    elif mode.endswith('drop'):m='without'
    elif mode.endswith('raw'):m='direct'
    else:m='tail'
    trust=reliable if mode.startswith('adapt') else True
    assert np.isfinite(F).all() and F.min()>=-1e-7 and F.max()<=1+1e-7, (F.min(),F.max())
    F=F.clip(0,1)
    out=reselect(F,e,h,w,valid,mild,cost,np.arange(28)>=4,priority=idx,mode=m,evidence=trust)
    r=out.ego;k=out.chosen;i=np.arange(len(k))
    return k,np.column_stack((r,r,F[i,r],F[i,k],out.common[i,r],out.common[i,k],out.increment[i,k],out.increment[i,r]))

def closure(warm,mem):
    def control(obs,poses,valid,pol,prefix):
        # Only the already observed warmup and factual prefix enter the decision.
        keys=[sha256(b''.join(p[i].tobytes() for p in [obs,prefix,valid,*poses])).digest() for i in range(len(obs))]
        j=np.array([i for i,k in enumerate(keys) if k not in mem],int)
        if len(j):
            current=prefix[j,40:] if warm else prefix[j]
            pred=a.world(obs[j],tuple(t[j] for t in poses),valid[j],current)
            for ii,i in enumerate(j):mem[keys[i]]=tuple(t[ii] for t in pred)
        reliable=prev.compatible(prefix[:,40:] if pol.endswith('late') and warm else prefix)
        scores=(np.stack(o) for o in zip(*(mem[k] for k in keys)))
        return policy(*scores,valid,reliable,pol.removeprefix('renew17'))
    return control
def run(tag,kind,seed,n,warm,policies):
    mod,k,env=environment(kind,warm)
    data=mod.sample(k,n,seed)
    path=output/f'{tag}_{kind}.csv.gz'
    if path.exists():raise FileExistsError(path)
    memo={}
    env['control17']=closure(warm,memo)
    rows=[];start=time.time()
    for j in range(0,n,192):
        memo.clear()
        d=data.iloc[j:j+192]
        reliable=prev.compatible(np.stack(warmup(trial17.S(**{f:v.to_numpy() for f,v in d.items()}),env['law'])[1],1)) if warm else np.zeros(len(d),bool)
        for p in policies:
            df=env['simulate'](k,d,p if p=='hold' else 'renew17'+p)
            df['mode']=p;df['kind']=kind;df['trust0']=reliable;df['seed']=seed;rows.append(df)
    q=pd.concat(rows,ignore_index=True)
    lost=q[q['mode']=='hold'].hit.to_numpy()
    ego=q[q['mode']=='ref'].ego.to_numpy()
    q['new']=q.bg&~lost[q.case]
    q['added']=q.ego&~ego[q.case]
    q['saved']=~q.ego&ego[q.case]
    print(tag,kind,'time',round(time.time()-start,2),int(q.trust0.sum()/len(policies)),q.groupby('mode')[['hit','ego','new','added','saved']].sum().T.to_dict('list'),flush=True)
    q.to_csv(path.with_suffix('.tmp'),compression='gzip',index=False)
    path.with_suffix('.tmp').replace(path)
if __name__=='__main__':
    name,part,parts,*modes=sys.argv[1:]
    for entry in suites[name][int(part)::int(parts)]:
        run(name,*entry,modes or 'hold ref legacy adapt adaptdrop adaptraw'.split())
