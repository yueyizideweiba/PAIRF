"""Directional lane audit and re-selection, without future states."""
import warnings
from pathlib import Path
import pandas as pd,numpy as np
import method
from surface import strips,supported,corners
import shapely as sh
from detection import gap
from timely import road_height
from method import ACTIONS,choose,vehicle_paths
method.DELAYS=np.zeros(1)
def corridor(town,e):
 paths=[]
 for k,a in strips(town).items():
    keep=((a[:,1]-e.x)**2+(a[:,2]-e.y)**2<95**2)&(np.abs(a[:,3]-e.z)<4.5)&(np.cos(a[:,4]-e.yaw)>=.5)
    for seg,ok in zip(np.split(a,np.flatnonzero(np.diff(keep))+1),np.split(keep,np.flatnonzero(np.diff(keep))+1)):
        if not ok[0] or len(seg)<2:continue
        pos=seg[:,1:3].copy()
        for i,j in [(0,1),(-1,-2)]:
            u=pos[i]-pos[j];pos[i]+=.085*u/max(1e-7,np.linalg.norm(u))
        lateral=np.c_[-np.sin(seg[:,4]),np.cos(seg[:,4])]*seg[:,5,None]*.5
        paths.append(sh.Polygon(np.r_[pos+lateral,(pos-lateral)[::-1]]).buffer(0))
 if not paths:return sh.Polygon()
 area=sh.union_all(paths).simplify(.002);sh.prepare(area)
 return area
def process(root):
 x=pd.read_csv(root/'replay.csv')
 a=pd.read_csv(root/'proposals.csv')
 rows=[]
 for key,q in a.groupby(['split','uid','eid','wait']):
    split,uid,eid,wait=key
    if not q["index"].eq(0).any():continue
    trace='confirm/' if split=='test' else 'external/' if split.startswith('external') else ''
    d=pd.read_csv(trace+'tracks/'+uid+'.csv.gz')
    f=int(q.execute.iloc[0]);e=d[(d.id==eid)&(d.f==f)].iloc[0]
    state=np.array([e.x,e.y,e.yaw,e.L,e.W,q.speed.iloc[0]])
    paths=vehicle_paths(state,np.arange(1,151)*.02)[0]
    area=corridor(uid.split('_')[0],e)
    legal=supported(area,corners(paths[...,:2],paths[...,2],e.L,e.W)).all(-1)
    legal&=supported(area,corners(state[:2],state[2],e.L,e.W)[None])[0]
    p=q.set_index('index').reindex(range(len(ACTIONS)))
    ok=p.F.notna().values&legal
    xnow=x[(x.split==split)&(x.uid==uid)&(x.eid==eid)&(x.wait==wait)]
    allowed=ok&p.rear_ok.eq(1).values
    assert len(p[p.index==0])==1
    for s in xnow.itertuples():
        if s.strategy=='record':continue
        ix=int(s.index)
        if not ok[0]: ix=-1
        elif s.strategy=='aeb':
            ix=int(np.where(ok&(ACTIONS[:,1]==0),ACTIONS[:,0],-1).argmax())
        elif s.strategy in ['protected','direct','brake','single','paired']:
            # Add the directional lane restriction to the original candidate set.
            # "protected" adds the independent guard by re-running the monitor on the current prefix.
            v=allowed.copy()
            if s.strategy in ['protected','direct','brake','single']:
                from margin import reserve
                if 'margin_cache' not in locals() or cache_key!=key:
                    method.DELAYS=np.zeros(2)
                    margin_cache=reserve(d[d.f<=f],eid)[0][0,:,0]
                    method.DELAYS=np.zeros(1);cache_key=key
                b,l=ACTIONS.T
                if np.min(p.F.values[(l==0)&v])<=.05:v&=l==0
                else:v&=(l==0)|(margin_cache>=np.minimum(.30,margin_cache[:,:1])-1e-6).all(0)
            if s.strategy=='single':v&=(ACTIONS[:,0]==0)|(ACTIONS[:,1]==0)
            ix=int(choose(v,p.F.values,p.H.values,s.strategy))
        rr=s._asdict(); del rr['Index']
        rr.update(index=ix,active=int(ix>0),b=ACTIONS[max(0,ix),0],lat=ACTIONS[max(0,ix),1],reason='available' if ok[0] else 'direction_unavailable')
        current=p.loc[ix] if ix>0 else xnow[xnow.strategy=='record'].iloc[0]
        for k in ['hit','at','object','min_gap']:rr[k]=current[k]
        rows.append(rr)
    a.loc[q.index,'direction']=legal[q['index'].values].astype(int)
 x=x[~((x.reason=='available')&(x.strategy!='record'))]
 y=pd.concat([x,pd.DataFrame(rows)])
 assert len(y)==len(pd.read_csv(root/'replay.csv'))
 y.to_csv(root/'direction.csv',index=False)
 a.to_csv(root/'direction_choices.csv',index=False)
 stat=[]
 for (split,w),v in y.groupby(['split','wait']):
    z=v.pivot(index=['uid','eid'],columns='strategy',values=['hit','index'])
    for k,b in v.groupby('strategy'):
        stat.append(dict(split=split,wait=w,strategy=k,n=len(b),contact=int(b.hit.sum()),removed=int(((z.hit.record==1)&(z.hit[k]==0)).sum()),added=int(((z.hit.record==0)&(z.hit[k]==1)).sum()),intervene=int(b.active.sum()),steer=(b.lat!=0).sum(),combo=((b.lat!=0)&(b.b>0)).sum(),changed_vs_protected=int((z['index'][k].clip(lower=0)!=z['index'].protected.clip(lower=0)).sum())))
 s=pd.DataFrame(stat)
 s.to_csv(root/'direction_results.csv',index=False)
 print(s.query('wait==7').to_string(index=False))
if __name__=='__main__':
 for name in ('.','third'): process(Path(name))
