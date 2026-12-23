"""Decision sensitivity when replacing only the frozen trajectory predictor."""
from pathlib import Path
import pandas as pd,numpy as np,sys
from sklearn.metrics import average_precision_score
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'physics'))
from capability import envelopes,choose,BRAKE,LATERAL
from replay_physics import bootstrap,same_count
items=[];pairs=[];rows=[];decisions={}
def check(name,z):
    z=z.copy()
    assert np.all(z.action.values.reshape(-1,20)==np.arange(20))
    z['recording']=z.ds+'_'+z.r.astype(str)
    for group,t in z.groupby('group',sort=False):
        one=t.iloc[::20].reset_index(drop=True)
        good=one.road.to_numpy()
        key=one.loc[good,['recording','e','f']].reset_index(drop=True)
        vals={k:t[k].to_numpy().reshape(-1,20)[good] for k in ['road','hit','new','w','wp','h','hp']}
        road,hit,new,w,wp,h,hp=vals.values()
        d=envelopes(one.speed[good])
        i=np.arange(len(w))
        def solve(sub=True,H=True,**kwargs):
            return choose(.5*(w+wp),.5*(h+hp)*H,road&sub,d,**kwargs)
        policy=solve()
        full=policy.selected
        decisions[name,group]=(key,full)
        for variant,a in [('PAIRF',full),('brake',solve(LATERAL==0).selected),('steer',solve(BRAKE==0).selected),
                      ('exclusive',solve((BRAKE==0)|(LATERAL==0)).selected),('noH',policy.reference),
                      ('noCost',solve(use_utilization=False).selected),('noCap',solve(cap=False).selected),
                      ('sameCount',same_count(key,full,policy.feasible,w))]:
            items.append(dict(model=name,group=group,mode=variant,AP=average_precision_score(one.hit,one.w),
                n_all=len(one),n=len(i),hits=hit[i,a].sum(),new=new[i,a].sum(),interventions=(a>0).sum(),change=(full!=a).sum()))
            pairs.append(dict(model=name,group=group,mode=variant,**bootstrap(key.recording,hit[i,a],hit[i,full])))
        rows.append(key.assign(model=name,group=group,a=full,grade=policy.grade,r=policy.reference,hit=hit[i,full],
                  new=new[i,full],rho=policy.utilization[i,full],refhit=hit[i,policy.reference]))
        for comp in ['map37','archive']:
            if (comp,group) in decisions:
                k,a=decisions[comp,group]
                assert key.equals(k)
                pairs.append(dict(model=name,group=group,mode=comp,**bootstrap(key.recording,hit[i,a],hit[i,full]),changed=(a!=full).sum()))

if __name__=='__main__':
    a=pd.read_csv(here/'replay_map37.csv.gz')
    if (here.parent/'inputs').exists():
        dest=here.parent/'inputs'
    else:dest=Path('revision/决策解析版/audit/method/inputs')
    b=pd.concat([pd.read_csv(dest/(k+'.csv.gz')) for k in ('main','extra')],ignore_index=True)
    for k in ['hit','new','road']:np.testing.assert_array_equal(a[k],b[k])
    for k in ['w','wp','h','hp']:a[k]=b[k]
    check('archive',a)
    for path in sorted(here.glob('replay_*.csv.gz'),key=lambda p:('map37' not in p.name,p.name)):
        check(path.name.removeprefix('replay_').split('.')[0],pd.read_csv(path))
    pd.DataFrame(items).to_csv(here/'decisions.csv',index=False)
    pd.DataFrame(pairs).to_csv(here/'outcomes.csv',index=False)
    pd.concat(rows,ignore_index=True).to_csv(here/'selected.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(pd.DataFrame(items).query('mode=="PAIRF"').to_string(index=False))
