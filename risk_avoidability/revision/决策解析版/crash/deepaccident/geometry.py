"""Check every proposal and matched record with independent polygon intersection."""
from pathlib import Path
import pandas as pd,numpy as np
import shapely as sh
from surface import corners
from method import vehicle_paths,ACTIONS
import method
from timely import road_height
method.DELAYS=np.zeros(1)
def run(root):
    a=pd.read_csv(root/'proposals.csv')
    x=pd.read_csv(root/'replay.csv')
    totals=[0,0]
    def check(cars,z,others,f,expected):
        ix=(others.f-f).to_numpy()
        boxes=sh.polygons(corners(others[['x','y']].to_numpy(),others.yaw.to_numpy(),others.L.to_numpy()[:,None,None],others.W.to_numpy()[:,None,None]))
        contact=sh.intersects(cars[:,ix],boxes[None])&(np.abs(z[:,ix]-others.z.to_numpy()[None])<=2.5)
        first=np.where(contact,others.f.to_numpy()[None],9999).min(1,initial=9999)
        assert np.array_equal(first,expected['at'].fillna(9999).values)
        totals[0]+=contact.size;totals[1]+=len(expected)
    for (split,uid,eid),q in x[x.strategy=='record'].groupby(['split','uid','eid']):
        prefix='external/' if split.startswith('external') else 'confirm/' if split=='test' else ''
        d=pd.read_csv(prefix+'tracks/'+uid+'.csv.gz')
        car=d[d.id==eid].set_index('f').sort_index()
        others=d[d.id!=eid]
        for wait,y in q.groupby('wait'):
            end=int(y.until.iloc[0])
            driver=car.loc[:end]
            rect=sh.polygons(corners(driver[['x','y']].to_numpy(),driver.yaw.to_numpy(),driver.L.to_numpy()[:,None,None],driver.W.to_numpy()[:,None,None]))
            check(rect[None],driver.z.to_numpy()[None],others[others.f<=end],1,y)
            p=a[(a.split==split)&(a.uid==uid)&(a.wait==wait)&(a.eid==eid)]
            if p.empty:continue
            f=int(p.execute.iloc[0]);e=car.loc[f];v=np.linalg.norm(car.loc[f,['x','y']].values-car.loc[f-1,['x','y']].values)*10
            state=np.array([e.x,e.y,e.yaw,e.L,e.W,v])
            path=vehicle_paths(state,np.arange(1,151)*.02)[0,p['index'].values,4::5]
            path=np.concatenate([np.broadcast_to(state[:3],(len(p),1,3)),path],1)[:,:1+end-f]
            ptr,z=road_height(uid.split('_')[0])
            zz=z[ptr.query(path[...,:2])[1]]
            zz=zz-zz[:,:1]+e.z
            boxes=sh.polygons(corners(path[...,:2],path[...,2],e.L,e.W))
            check(boxes,zz,others[others.f.between(f,end)],f,p)
    print(root,'replay and proposal paths',totals[1],'pairs',totals[0],'first overlap frame mismatches',0)
if __name__=='__main__':
 for k in ('.','third'): run(Path(k))
