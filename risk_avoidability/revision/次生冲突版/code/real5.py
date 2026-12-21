from pathlib import Path
import pandas as pd, numpy as np
from shapely.geometry import Polygon
route=next(Path('highD_inD_exiD_rounD/exiD-dataset').rglob('79_tracks.csv'))
data=pd.read_csv(route,usecols='trackId frame xCenter yCenter heading width length xVelocity yVelocity'.split())
d=data.query('5150<=frame<=5225 and trackId in [195,197,187,192]').copy()
def box(r):
 a=np.deg2rad(r.heading)
 return Polygon(np.array([[-1,-1],[-1,1],[1,1],[1,-1]])*[r.length/2,r.width/2]@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])+[r.xCenter,r.yCenter])
b=[d[d.trackId==k].sort_values('frame').set_index('frame') for k in [197,195]]
assert b[0].index.equals(b[1].index) and len(b[0])==76
g=[box(r).distance(box(s)) for r,s in zip(b[0].itertuples(),b[1].itertuples())]
print('minimum distance on recorded paths',np.min(g),np.argmin(g))
print(d[d.frame.isin([5150,5222])].round(2))
assert np.min(g)>0
dst=Path(__file__).parent/'study'
for k,u in d[d.frame==5150].set_index('trackId').iterrows():
 v=pd.read_csv(dst/'view_exiD_79_197_5150.csv').set_index('id').loc[k]
 assert abs(v.X-u.xCenter)<1e-4 and abs(v.Y-u.yCenter)<1e-4 and abs(v.width-u.width)<1e-4 and abs(v.length-u.length)<1e-4
 assert abs(np.cos(np.deg2rad(u.heading))-np.sin(v.yaw))<1e-5
pd.DataFrame(dict(frame=range(5150,5226),measured_gap=g)).to_csv(dst/'measured5.csv',index=False)
