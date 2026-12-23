from check import data
import numpy as np,pandas as pd,json
from pathlib import Path

def analyze():
    screen=data('screen')
    cases=data('result')
    candidates=data('actions')
    pred=pd.read_csv('candidate.csv.gz')
    c=cases.copy()
    c['F']=np.where(c.method=='cv',c.cv_risk,c.risk)
    c['H']=c.increment
    v=pd.concat([c,pred],ignore_index=True)
    if Path('out').is_dir():
     screen.to_csv('screen.csv',index=False)
     candidates.to_csv('actions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
     cases.to_csv('result.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    v['turn']=(v.l!=0)&(v.b==0)
    v['braking']=(v.l==0)&(v.b!=0)
    v['hard']=v.b>=4
    v['fail']=(v.hit>0)|(v.roadfailed>0)
    key=['uid','ego','n0','n1','delay','early','kind']
    h=v[v.method=='hold'][key+['hit','primary','other']]
    v=v.merge(h,on=key,suffixes=('','_hold'),validate='many_to_one')
    v['added']=(v.hit==1)&(v.hit_hold==0)
    v['removed']=(v.hit==0)&(v.hit_hold==1)
    v['induced_other']=(v.other==1)&(v.other_hold==0)
    v['avoided_other']=(v.other==0)&(v.other_hold==1)
    v['swapped']=(v.primary==0)&(v.primary_hold==1)&v.induced_other
    out=[];contrast=[];diff=[]
    rng=np.random.default_rng(7031)
    for (kind,early,delay),r in v.groupby(['kind','early','delay']):
        q=r[r.method=='spread_rear_full'].set_index(['uid','ego']).sort_index()
        ids=q.index.get_level_values('uid')
        names,ix=np.unique(ids,return_inverse=True)
        boot=rng.integers(len(names),size=(20000,len(names)))
        for method,g in r.groupby('method'):
            x=g.set_index(['uid','ego']).sort_index()
            assert (x.index==q.index).all()
            stat={k:int(x[k].sum()) for k in ['hit','primary','other','changed','braking','turn','combo','hard','roadfailed','removed','added','induced_other','avoided_other','swapped']}
            out.append(dict(kind=kind,early=early,delay=delay,method=method,N=len(x),scenarios=len(names),**stat))
            for item in ['hit','other','primary','induced_other','hard','fail']:
                b=x[item].astype(int).values;a=q[item].astype(int).values
                den=np.bincount(ix)[boot].sum(1)
                nb=np.bincount(ix,weights=a-b)[boot].sum(1)
                lo,hi=np.quantile(100*nb/den,[.025,.975])
                contrast.append(dict(kind=kind,early=early,delay=delay,baseline=method,test='spread_rear_full',metric=item,count=len(x),scenes=len(names),off=int(b.sum()),on=int(a.sum()),added=int((b<a).sum()),removed=int((b>a).sum()),delta=round(100*(a-b).mean(),4),lo=round(lo,4),hi=round(hi,4)))
            for i,row in x.iterrows():
                other=q.loc[i]
                if row['index']!=other['index']:
                    diff.append(dict(kind=kind,early=early,delay=delay,baseline=method,test='spread_rear_full',uid=i[0],ego=i[1],base_index=row['index'],new_index=other['index'],base_hit=row.hit,new_hit=other.hit,base_first=row.first_id,new_first=other.first_id,base_gap=row.min_gap,new_gap=other.min_gap))
    pd.DataFrame(out).to_csv('summary.csv',index=False)
    pd.DataFrame(contrast).to_csv('paired.csv',index=False)
    pd.DataFrame(diff).to_csv('changes.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(pd.DataFrame(out).query("kind=='mutual' and method in ['hold','full','spread_rear_full','spread_rear_brake','spread_rear_steer','spread_rear_separate','spread_paired_full','spread_ego_direct']").to_string(index=False))
    print(pd.DataFrame(contrast).query("kind=='mutual' and metric=='hit' and baseline in ['hold','full','spread_rear_brake']").to_string(index=False))
    print('seen',screen.groupby(['kind','early','code']).size())
if __name__=='__main__':analyze()
