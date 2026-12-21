"""Generate figures only from audited positions. No cached sprites for pedestrians."""
from diagrams import *
import recheck as rc
from decision import select
from benchmark import replay_grid
from dataclasses import replace
import os as _os
cache=Path(_os.environ.get('PAIR_SCENES','/tmp/sceneaudit'));cache.mkdir(exist_ok=True)
def details(key):
    ds,r,e,t=key
    p=cache/('_'.join(map(str,key))+'.pkl')
    if not p.exists():
        name=f'{ds}_{r}';fil=rc.tmp/name
        if not fil.exists():fil=rc.site/name
        _,_,rows=pickle.loads(fil.read_bytes())
        rows=[u for u in rows if u[0]==e and u[1]['frame']==t]
        assert len(rows)==1
        missing,log=rc.vet(ds,r,rows)
        sets,_=rc.filter_rows(ds,r,rows,missing)
        p.write_bytes(pickle.dumps((sets,log)))
    return pickle.loads(p.read_bytes())
@lru_cache(12)
def get(key):
    ds,r,e,t=key
    sets,log=details(key);parts=sets[1][0][2]
    obj=parts[0][0];ids=[o.track_id for _,o,*_ in parts]
    cur={e:obj,**{o.track_id:o for _,o,*_ in parts}}
    pred={o.track_id:q for _,o,q,*_ in parts}
    gt={o.track_id:g for _,o,_,g,_ in parts}
    pp=next(Path('highD_inD_exiD_rounD/'+ds+'-dataset').rglob('%02d_recordingMeta.csv'%r)).parent
    bg,ext=BG.load(ds,r,str(pp))
    assert abs(ext[1]/bg.shape[1]-log[7])<1e-8
    c=S(ds=ds,rid=r,e=e,f=t,cur=cur,ids=ids,p=ids[0],center=np.array(obj.position),obj=obj,parts=parts,gt=gt,bg=bg,ext=ext,pred=pred)
    c.raw={o.track_id:q for _,o,q,*_ in sets[0][0][2]}
    c.pose=m.poses([obj]);c.xy,c.yaw=[v[0] for v in c.pose[:2]]
    c.data,c.margin=m.transformed(parts,c.pose,np.zeros(len(parts),int))
    c.margin=c.margin.reshape(-1,2,20)
    c.tab=m.run(ds,r,sets[1])
    phase,ref,a=select(*[c.tab[k].to_numpy()[None] for k in ('w','h','road')])
    c.status,c.ref,c.sel=phase[0],ref[0],a[0]
    rows=[]
    for i,o in cur.items():
        px,py=o.position[0]/log[7],o.position[1]/log[7]*(1 if ds=='highD' else -1)
        rows.append([ds,r,e,t,i,o.cls,*o.position,o.yaw,px,py,*o.dimensions[::2],np.linalg.norm(o.velocity),c.status,c.sel])
    pd.DataFrame(rows,columns='dataset recording ego frame id cls X Y yaw column row width length speed phase selection'.split()).to_csv(m.out/('legacy_view_'+'_'.join(map(str,key))+'.csv'),index=False)
    return c
def report(key):
    c=get(key)
    print(key,'phase,ref,a',c.status,c.ref,c.sel,'IDs',[(i,o.cls,round(o.dimensions[2],1),np.round(o.position,1).tolist()) for i,o in c.cur.items()])
    print(c.tab.query('road or action==0')[['action','w','h','hit','new']].round(3).to_numpy().tolist(),flush=True)
def sgrid(key,h=14,step=.25):
    from stable import stabilize,official
    stabilize()
    c=get(key)
    x,z,pts=mesh(c.center,h,step)
    v,M=inputs(*zip(*[p[:3] for p in c.parts]))
    g=(pts-c.center)@M[0]
    y=replay_grid(c.parts,M[0],g)
    prob=1-(1-quadrature(v[:,:1],g,128)[:,0].clip(0,1)).prod(0)
    tum=official(c.parts,g)
    ij=len(y)//2
    assert np.isclose(prob[ij],c.tab.w[0],atol=1.e-5) and y[ij]==c.tab.hit[0]
    print('field',key,prob[ij],tum[ij],y[ij],prob.max(),tum.max(),flush=True)
    np.savez_compressed(m.out/('spatial_'+str(c.e)+'.npz'),x=x,z=z,score=np.array([y,tum,prob]).reshape(3,len(z),len(x)))
I=('inD',12,211,16675)
D=('rounD',13,66,2453)
Q=('rounD',17,247,8762)
if __name__=='__main__':
    for key in [I,R,T,D,Q,X]:report(key)
    for key in [I,R,T,Q]:sgrid(key,14,.25)
